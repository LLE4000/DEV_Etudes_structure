# -*- coding: utf-8 -*-
"""La rubrique « PROFILÉS » de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3 ; refonte du 01/12/2026) : le
CATALOGUE DES PROFILÉS sur la largeur, une barre compacte, un aperçu du profilé choisi et sa fiche agrandie.

- La BARRE : la recherche, les séries courantes, les menus « Filtres » (trois filtres numériques, unités dites) et
  « Affichage » (colonnes, nombre de lignes, tri), les filtres et le tri posés en pastilles qu'un clic retire, le nombre
  de profilés ; puis les familles en pastilles, groupe par groupe (``FAMILLES_DEFAUT`` cochées à l'ouverture). Le tri
  se règle d'abord par un clic sur un en-tête.
- Le TABLEAU : la liste, les colonnes visibles, les cellules, le plus léger qui satisfait les filtres, les raisons d'un
  tableau vide — ceux du module « Catalogue des profilés » (la colonne « Famille » en moins, sauf si « Affichage » la
  demande : ``COL_FAMILLE``) (api_web/catalogue.py, qui les tient de
  acier/profiles/consultation.py, extrait mot pour mot de l'écran Streamlit). Une ligne se choisit au clic, au clavier
  (flèches, Entrée : js/biblio.js) ou au doigt.
- L'APERÇU (la bande) : le profilé EXACT — désignation, masse, norme et série, sa section dessinée avec ses axes et
  TOUTES ses cotes (api_web/dessin_catalogue.section, ``complet``), A, I, W_el, W_pl et i sur les deux axes (u-v d'une
  cornière, I_t et W_t d'un creux) ; « Agrandir la fiche ». Au PC il est à côté du tableau, à la tablette dessous, au
  téléphone une bande compacte qui reste au bas de l'écran (css/bibliotheque-acier.css).
- La FICHE AGRANDIE (le volet de js/biblio.js) : le dessin en grand, puis TOUTES les propriétés groupe par groupe avec
  leur formule (``CW.formules``, valeurs substituées) ou leur définition, les propriétés absentes ou sans objet DITES
  (``absentes``), la méthode de I_t, la remarque propre au profilé (``note`` du catalogue), les sources.

Aucune valeur n'est écrite ici (R2, R3) : les nombres viennent de acier/donnees/profiles.json, ce fichier CHOISIT et MET
EN FORME. Les briques communes aux trois rubriques de l'acier (``_bloc``, ``_tete_fiche``, ``_fiche``) sont celles de
api_web/biblio_acier.py, lues à l'appel (ce module-ci y est importé) ; les paramètres et les briques HTML, celles de la
Bibliothèque Béton armé (api_web/biblio_beton.py).

Les adresses d'avant la refonte se relisent telles quelles : familles, recherche, courants, tri, ordre, colonnes,
lignes, f1…f3, min1…max3, filtres, profil (tests/test_api_web_bibliotheque_profils.py).
"""
from typing import Dict, List, Optional, Sequence, Tuple

from acier.profiles import catalogue as CAT
from acier.profiles import consultation as CO
from acier.profiles import familles as F
from acier.profiles.designation import ecrite

from . import biblio_beton as BB
from . import catalogue as CW
from . import commun as C
from . import dessin_catalogue as D

NBSP = C.NBSP
Lecture = BB.Lecture
RECHERCHE_MAX = 60
AUCUNE = "aucune"                      # « familles = aucune » : aucune famille cochée (un vide reprendrait le défaut)
BORNE = 1e12
ORDRES = (("croissant", "↑ croissant"), ("decroissant", "↓ décroissant"))
GROUPES = CW.GROUPES_FAMILLES          # les noms des groupes de familles : ceux du catalogue
# le nom COURT d'un groupe dans la barre (son nom entier au survol)
GROUPES_COURTS = {"I/H": "I et H", "U": "U", "L": "Cornières", "creux": "Creux", "plein": "Pleins"}
# l'aperçu : les propriétés lues sur les deux axes (ligne, symbole, clé y-y, clé z-z)
AXES_APERCU = (("I", "Iy", "Iz"), ("W_el", "Wel_y", "Wel_z"), ("W_pl", "Wpl_y", "Wpl_z"), ("i", "iy", "iz"))
K_APERCU = 1.7                         # les cotes de l'aperçu, 1,7 fois celles du dessin ordinaire (lisibles dans un petit cadre)
TEXTE_AGRANDIR = "Agrandir la fiche"
# les familles cochées à l'ouverture de la rubrique (retour du propriétaire, 01/12/2026 : les plus employées) — le
# module « Catalogue des profilés » garde les siennes (CO.reglages_initiaux) ; une adresse qui porte « familles » garde
# les siennes, et un profilé demandé sans « familles » fait cocher la sienne (``_lire_profils``)
FAMILLES_DEFAUT = ("IPE", "HEA", "HEB", "UPN")
# la colonne « Famille » du tableau : masquée par défaut (le nom du profilé dit sa famille), proposée dans « Affichage »
# · « Colonnes » ; l'adresse la porte dans « colonnes », en tête (« colonnes=famille,h,b »)
COL_FAMILLE = "famille"


def _acier():
    """La Bibliothèque Acier (api_web/biblio_acier.py), pour ses briques communes aux trois rubriques : lue à l'appel,
    parce qu'elle importe ce module-ci."""
    from . import biblio_acier
    return biblio_acier


# ================================================================================================ les paramètres
def _liste_txt(v) -> Optional[List[str]]:
    """Une liste écrite comme l'adresse la porte (« IPE,HEA ») ; une vraie liste passe ; None si illisible."""
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return None


def _joint(xs: Sequence[str]) -> str:
    return ",".join(xs)


def _lire_profils(params: Optional[Dict]) -> Tuple[Lecture, Dict]:
    """Les paramètres de la rubrique « Profilés » relus — la recherche du catalogue (``r``, la forme que
    api_web/catalogue.py attend) et ``L.out`` (ce que l'adresse garde)."""
    L = Lecture(params)
    b = L.brut
    defaut = CO.reglages_initiaux()
    toutes = CO.toutes_familles()
    # les familles (celles de la rubrique par défaut : FAMILLES_DEFAUT)
    v = b.get("familles")
    implicites = v is None or (isinstance(v, str) and not v.strip())
    if implicites:
        fams = CO.familles_ordonnees(FAMILLES_DEFAUT)
    elif v == AUCUNE:
        fams = []
    else:
        xs = _liste_txt(v)
        if xs is None:
            L._dit("familles", "ignoré : liste illisible")
            xs = list(FAMILLES_DEFAUT)
        inconnues = [x for x in xs if x not in toutes]
        if inconnues:
            L._dit("familles", f"ignoré en partie : « {', '.join(inconnues)[:40]} » n'est pas une famille du catalogue")
        fams = CO.familles_ordonnees([x for x in xs if x in toutes])
    L.out["familles"] = _joint(fams) if fams else AUCUNE
    # la recherche : un TEXTE (échappé partout où il est écrit), borné
    rech = b.get("recherche", "")
    rech = "" if rech is None else str(rech)
    if len(rech) > RECHERCHE_MAX:
        L._dit("recherche", f"coupée à {RECHERCHE_MAX} caractères")
        rech = rech[:RECHERCHE_MAX]
    rech = "".join(ch for ch in rech if ch.isprintable())
    L.out["recherche"] = rech
    courants = L.case("courants", defaut["courants"])
    tri = L.choix("tri", [""] + CO.cles_colonnes(), defaut["tri"])
    ordre = L.choix("ordre", tuple(k for k, _ in ORDRES), "decroissant" if defaut["decroissant"] else "croissant")
    # les colonnes : les propriétés du catalogue, et « famille » (la colonne Famille, masquée par défaut)
    v = b.get("colonnes")
    famille = False
    if v is None or (isinstance(v, str) and not v.strip()):
        cols = list(defaut["colonnes"])
    elif v == AUCUNE:
        cols = []
    else:
        xs = _liste_txt(v)
        if xs is None:
            L._dit("colonnes", "ignoré : liste illisible")
            xs = list(defaut["colonnes"])
        famille = COL_FAMILLE in xs
        xs = [x for x in xs if x != COL_FAMILLE]
        inconnues = [x for x in xs if x not in CAT.LIBELLE]
        if inconnues:
            L._dit("colonnes", f"ignoré en partie : « {', '.join(inconnues)[:40]} » n'est pas une propriété du catalogue")
        cols = CO.colonnes_ordonnees([x for x in xs if x in CAT.LIBELLE])
    L.out["colonnes"] = _cols_txt(cols, famille)
    lignes = L.choix("lignes", CW.LIGNES, CW.LIGNES_DEFAUT)
    # les filtres numériques : f1…f3 (la propriété), min1…, max1… ; « filtres = effacer » les vide tous. Une propriété
    # ne se filtre qu'une fois (le catalogue refuse la seconde) ; les filtres posés passent devant, sans trou.
    effacer = b.get("filtres") == "effacer"
    poses: List[Dict] = []
    if not effacer:
        for i in range(1, CO.N_FILTRES + 1):
            cle = L.choix(f"f{i}", [""] + CO.cles_colonnes(), "")
            mini = L.nombre(f"min{i}", None, -BORNE, BORNE, vide=None)
            maxi = L.nombre(f"max{i}", None, -BORNE, BORNE, vide=None)
            if not cle:
                continue
            if any(f["cle"] == cle for f in poses):
                L._dit(f"f{i}", f"ignoré : {CO.entete(cle)} est déjà filtrée (une propriété ne se filtre qu'une fois)")
                continue
            poses.append({"cle": cle, "min": mini, "max": maxi})
    filtres = poses + [{"cle": "", "min": None, "max": None} for _ in range(CO.N_FILTRES - len(poses))]
    for i in range(1, CO.N_FILTRES + 1):
        for k in ("f", "min", "max"):
            L.out.pop(f"{k}{i}", None)
    for i, f in enumerate(filtres, 1):
        L.out[f"f{i}"] = f["cle"]
        L.out[f"min{i}"] = f["min"]
        L.out[f"max{i}"] = f["max"]
    L.out["filtres"] = ""
    # le profilé ouvert : un nom du catalogue (un nom inconnu est dit ; un profilé que les filtres écartent laisse la
    # place au premier de la liste, sans message — la règle du catalogue)
    nom = b.get("profil")
    profil = None
    if isinstance(nom, str) and nom.strip():
        if nom in CAT.par_nom():
            profil = nom
        else:
            L._dit("profil", f"ignoré : « {nom[:40]} » n'est pas un profilé du catalogue")
    # un profilé demandé SANS « familles » (« profil=HEM 300 ») : sa famille est cochée, pour qu'il se montre et s'ouvre
    # même hors des familles par défaut ; une adresse qui porte « familles » garde les siennes
    if profil is not None and implicites:
        fam = CAT.par_nom()[profil]["famille"]
        if fam not in fams:
            fams = CO.familles_ordonnees(list(fams) + [fam])
            L.out["familles"] = _joint(fams)
    r = {"familles": fams, "recherche": rech, "filtres": filtres, "courants": courants, "persos": [], "tri": tri,
         "decroissant": ordre == "decroissant", "colonnes": cols, "fiche": profil, "compare": [], "lignes": lignes,
         "col_famille": famille}
    return L, r


def _cols_txt(cols: Sequence[str], famille: bool) -> str:
    """Les colonnes telles que l'adresse les porte : « famille » en tête si elle est montrée, puis les propriétés dans
    l'ordre du catalogue ; « aucune » si rien."""
    return _joint(([COL_FAMILLE] if famille else []) + list(CO.colonnes_ordonnees(cols))) or AUCUNE


# ================================================================================================ la barre
def _puce(texte: str, valeur: str, on: bool, titre: str = "", petit: str = "") -> str:
    """Une pastille : ``texte`` (du HTML : un symbole et ses indices tiennent dans UN élément — la pastille aligne ses
    enfants avec un écart) et ``petit`` (l'unité d'une colonne) ; ``valeur`` : ce qu'un clic règle."""
    t = f' title="{C.esc(titre)}"' if titre else ""
    p = f"<small>{petit}</small>" if petit else ""
    return (f'<button type="button" class="fchip{" on" if on else ""}" data-valeur="{C.esc(valeur)}" aria-pressed="{"true" if on else "false"}"{t}>'
            f'<span class="bib-pt">{texte}</span>{p}</button>')


def _puces_familles(fams: Sequence[str]) -> str:
    """Les familles en pastilles COMPACTES, groupe par groupe (celles du catalogue) : le nom court du groupe, puis ses
    familles ; le libellé et le nombre de profilés de chacune au survol. Chaque pastille porte la liste qu'un clic donne
    (la sienne ajoutée ou retirée) ; « Toutes », « Aucune »."""
    comptes = dict(CAT.familles_presentes())
    sel = set(fams)
    out = ""
    for g, membres in CAT.groupes_presents():
        bt = ""
        for f in membres:
            apres = CO.familles_ordonnees(sel ^ {f})
            n = comptes.get(f, 0)
            bt += _puce(C.esc(f), _joint(apres) or AUCUNE, f in sel, f'{F.FAMILLES[f]["libelle"]} · {n} profilé{"s" if n > 1 else ""}')
        out += (f'<span class="bib-grp"><span class="bib-grp-t" title="{C.esc(GROUPES.get(g, g))}">{C.esc(GROUPES_COURTS.get(g, g))}</span>'
                f'{bt}</span>')
    out += (f'<span class="bib-grp bib-grp-a">{_puce("Toutes", _joint(CO.toutes_familles()), False)}'
            f'{_puce("Aucune", AUCUNE, False)}</span>')
    return f'<div class="bib-puces" data-param="familles" role="group" aria-label="Familles">{out}</div>'


def _texte(cle: str, valeur: str, vide: str = "") -> str:
    return (f'<div class="field text bib-txt">{C.icon("search")}<input type="search" data-param="{C.esc(cle)}" value="{C.esc(valeur)}" '
            f'placeholder="{C.esc(vide)}" maxlength="{RECHERCHE_MAX}" spellcheck="false" autocomplete="off" aria-label="Rechercher un profilé"></div>')


def _borne(cle: str, valeur: Optional[float], unite: str) -> str:
    v = "" if valeur is None else C.nb(valeur, 6)
    u = f'<span class="u">{C.esc(unite)}</span>' if unite else ""
    return f'<div class="field bib-borne"><input data-param="{C.esc(cle)}" inputmode="decimal" value="{C.esc(v)}" placeholder="—">{u}</div>'


def _menu(garde: str, icone: str, titre: str, corps: str, compte: str = "") -> str:
    """Un menu déroulant de la barre (« Filtres », « Affichage ») : un ``<details data-garde>`` que js/biblio.js garde
    ouvert d'une réponse à l'autre (on y règle plusieurs choses de suite) et referme d'un clic dehors ou d'Échap."""
    n = f'<b class="bib-plus-k">{compte}</b>' if compte else ""
    return (f'<details class="bib-plus" data-garde="{garde}"><summary class="btn sm">{C.icon(icone)}<span>{titre}</span>{n}'
            f'{C.icon("chevron-down")}</summary><div class="bib-plus-c">{corps}</div></details>')


def _colonnes(cols: Sequence[str], famille: bool) -> str:
    """« Colonnes » (dans « Affichage ») : la colonne « Famille » (masquée par défaut : le nom du profilé dit sa
    famille), puis les propriétés en pastilles groupe par groupe (celles du catalogue), chacune avec la liste qu'un clic
    donne, son unité en petit et sa définition au survol."""
    sel = set(cols)
    corps = (f'<div class="bib-plus-g"><span class="bib-grp-t">Désignation</span><div class="bib-plus-p">'
             f'{_puce("Famille", _cols_txt(cols, not famille), famille, "La famille de chaque profilé (son nom la dit déjà)")}</div></div>')
    for g in CAT.GROUPES_COLONNES:
        bt = "".join(_puce(CW.symbole(c), _cols_txt(sel ^ {c}, famille), c in sel,
                           CO.entete(c) + (" — " + CAT.AIDE_COLONNES[c] if c in CAT.AIDE_COLONNES else ""), C.esc(CAT.UNITE.get(c, "")))
                     for c in CAT.colonnes_du_groupe(g))
        corps += f'<div class="bib-plus-g"><span class="bib-grp-t">{C.esc(g)}</span><div class="bib-plus-p">{bt}</div></div>'
    livrees = CO.reglages_livres()["colonnes"]
    corps += (f'<div class="bib-plus-g bib-plus-a">{_puce("Colonnes livrées", _joint(livrees), False, "les colonnes par défaut du catalogue")}'
              f'{_puce("Aucune", AUCUNE, False)}<span class="bib-plus-n">Les colonnes vides pour les familles affichées sont masquées d\'elles-mêmes.</span></div>')
    return (f'<div class="bib-aff-b"><span class="bib-aff-t">Colonnes · {len(cols)}/{len(CO.cles_colonnes())}</span>'
            f'<div class="bib-plus-cols" data-param="colonnes">{corps}</div></div>')


def _symbole_unite(c: str) -> Tuple[str, str]:
    return CW.symbole(c), C.esc(CAT.UNITE.get(c, ""))


def _texte_filtre(f: Dict) -> str:
    """Un filtre posé, écrit avec son unité (« I<sub>y</sub> ≥ 8 000 cm⁴ », « 10 ≤ A ≤ 12 cm² »)."""
    s, u = _symbole_unite(f["cle"])
    u = f"{NBSP}{u}" if u else ""
    if f["min"] is not None and f["max"] is not None:
        return f"{C.nb(f['min'], 6)} ≤ {s} ≤ {C.nb(f['max'], 6)}{u}"
    if f["min"] is not None:
        return f"{s} ≥ {C.nb(f['min'], 6)}{u}"
    return f"{s} ≤ {C.nb(f['max'], 6)}{u}"


def _pastilles_posees(r: Dict) -> str:
    """Ce qui restreint ou ordonne la liste, VISIBLE dans la barre même menus fermés : chaque filtre borné (un clic le
    retire), le tri (un clic revient à l'ordre du catalogue)."""
    out = ""
    for i, f in enumerate(r["filtres"], 1):
        if f["cle"] and (f["min"] is not None or f["max"] is not None):
            out += (f'<span class="bib-pose" data-param="f{i}"><button type="button" class="fchip on" data-valeur="" title="Retirer ce filtre">'
                    f'<span class="bib-pt">{_texte_filtre(f)}</span>{C.icon("x")}</button></span>')
    if r["tri"]:
        s, _u = _symbole_unite(r["tri"])
        out += (f'<span class="bib-pose" data-param="tri"><button type="button" class="fchip" data-valeur="" title="Revenir à l\'ordre du catalogue">'
                f'<span class="bib-pt">tri : {s} {"↓" if r["decroissant"] else "↑"}</span>{C.icon("x")}</button></span>')
    return out


def _filtres(r: Dict) -> Tuple[str, int]:
    """Le corps du menu « Filtres » : les filtres posés et une ligne libre tant qu'il en reste (la propriété avec son
    unité, ≥ min, ≤ max, l'unité près de chaque borne) ; « Effacer les filtres ». Rend (html, filtres bornés)."""
    k = sum(1 for f in r["filtres"] if f["cle"])
    opts = [("", "— propriété —")] + [(c, CO.entete(c)) for c in CO.cles_colonnes()]
    corps = ""
    for i, f in enumerate(r["filtres"][:min(CO.N_FILTRES, k + 1)], 1):
        u = CAT.UNITE.get(f["cle"], "") if f["cle"] else ""
        corps += f'<div class="bib-filtre">{BB._champ(f"f{i}", f"Filtre {i}", BB._select(f"f{i}", f["cle"], opts))}'
        if f["cle"]:
            corps += (BB._champ(f"min{i}", "min ≥", _borne(f"min{i}", f["min"], u))
                      + BB._champ(f"max{i}", "max ≤", _borne(f"max{i}", f["max"], u)))
        corps += "</div>"
    if k:
        corps += _acier()._bloc("", f'<div class="seg" data-param="filtres"><button type="button" data-valeur="effacer">{C.icon("x")}Effacer les filtres</button></div>')
    corps += ('<span class="bib-plus-n">Les bornes portent sur les familles cochées (et les séries courantes si la case est cochée) ; '
              'un profilé sans la propriété filtrée est écarté ; le tri ordonne ce qui reste.</span>')
    bornes = sum(1 for f in r["filtres"] if f["cle"] and (f["min"] is not None or f["max"] is not None))
    return corps, bornes


def _affichage(r: Dict, n: int, montres: int) -> str:
    """Le corps du menu « Affichage » : les colonnes, le nombre de lignes, le tri (qui se règle aussi d'un clic sur un
    en-tête du tableau) et son ordre."""
    cles = CO.cles_colonnes()
    opts_tri = [("", "ordre du catalogue")] + [(c, CO.entete(c)) for c in cles]
    tri = (BB._champ("tri", "Trier par", BB._select("tri", r["tri"], opts_tri),
                     "Un clic sur l'en-tête d'une colonne trie aussi ; un second clic renverse l'ordre.")
           + (_acier()._bloc("Ordre", BB._segments("ordre", "decroissant" if r["decroissant"] else "croissant", ORDRES)) if r["tri"] else ""))
    lignes = _acier()._bloc(f"Lignes · {montres} sur {n}", BB._segments("lignes", r["lignes"], [(x, str(x) if x else "Toutes") for x in CW.LIGNES]),
                            "le profilé ouvert reste toujours montré")
    return f'<div class="bib-aff-l">{lignes}{tri}</div>{_colonnes(r["colonnes"], r["col_famille"])}'


def _barre_profils(r: Dict, n: int, montres: int) -> str:
    """La barre compacte : la recherche, les séries courantes, « Filtres » et « Affichage », ce qui est posé, le nombre
    de profilés ; puis les familles."""
    corps_f, bornes = _filtres(r)
    l1 = (f'<span class="bib-p bib-p-rech">{_texte("recherche", r["recherche"], "HEA 100 · IPE 750 · 100×100 · L 50…")}</span>'
          + BB._champ("courants", "", BB._case("courants", r["courants"], "Séries courantes", CO.AIDE_COURANTS))
          + f'<span class="bib-p bib-p-menu">{_menu("filtres", "filter", "Filtres", corps_f, str(bornes) if bornes else "")}</span>'
          + f'<span class="bib-p bib-p-menu">{_menu("affichage", "layout-grid", "Affichage", _affichage(r, n, montres))}</span>'
          + _pastilles_posees(r)
          + f'<span class="bib-compte" aria-live="polite">{C.fr(n, 0)} profilé{"s" if n > 1 else ""}</span>')
    return BB._barre(l1, _puces_familles(r["familles"]))


# ================================================================================================ le tableau
def _entetes(cols: Sequence[str], tri: str, desc: bool, famille: bool) -> str:
    """Les en-têtes : un clic trie par la colonne (un second clic renverse l'ordre) ; « Profilé » revient à l'ordre du
    catalogue. La définition au survol (celle du catalogue). « Famille » seulement si elle est demandée."""
    th = (f'<th class="nm"{BB._sel({"tri": ""})} title="Profilé — un clic : l\'ordre du catalogue">Profilé</th>'
          + ('<th class="fa">Famille</th>' if famille else ""))
    for c in cols:
        on = c == tri
        fl = f'<i>{"↓" if desc else "↑"}</i>' if on else ""
        ordre = ("croissant" if desc else "decroissant") if on else "croissant"
        aide = CAT.AIDE_COLONNES.get(c, "")
        titre = CO.entete(c) + (" — " + aide if aide else "") + " — un clic trie par cette colonne"
        th += (f'<th class="n{" on" if on else ""}"{BB._sel({"tri": c, "ordre": ordre})} title="{C.esc(titre)}">'
               f'<span class="s">{CW.symbole(c)}{fl}</span><span class="u">{C.esc(CAT.UNITE.get(c, "")) or "&nbsp;"}</span></th>')
    return f"<thead><tr>{th}</tr></thead>"


def _ligne(p: Dict, ligne: Dict, cols: Sequence[str], tri: str, ouvert: Optional[str], leger: Optional[str], famille: bool) -> str:
    on = p["nom"] == ouvert
    mk = '<i class="mk" title="le plus léger qui satisfait les filtres">★</i>' if p["nom"] == leger else ""
    fa = f'<td class="fa">{C.esc(p["famille"])}</td>' if famille else ""
    tds = "".join(f'<td{" class=" + chr(34) + "tri" + chr(34) if c == tri else ""}>{CW._valeur(ligne[CO.entete(c)], c)}</td>' for c in cols)
    return (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"profil": p["nom"]})}>'
            f'<th class="nm{" cur" if on else ""}">{C.esc(ecrite(p["nom"]))}{mk}</th>{fa}{tds}</tr>')


def _ailleurs(r: Dict) -> List[Dict]:
    """Les profilés que la recherche trouverait dans TOUTES les familles, filtres et séries gardés : un tableau vide
    parce que la famille cherchée n'est pas cochée (« HD 400 » dans les familles par défaut) se répare d'un clic."""
    if not r["recherche"].strip():
        return []
    return CO.liste(CO.toutes_familles(), r["recherche"], r["filtres"], r["courants"], [], "", False)


def _tableau_profils(r: Dict, v: Dict) -> Tuple[str, int]:
    """Le tableau des profilés (la liste du catalogue, ses colonnes, la colonne de tri en tête) : au plus ``lignes``
    lignes, le profilé ouvert toujours montré (après « … n lignes … » s'il est plus loin). Rend (html, lignes montrées)."""
    lst = v["liste"]
    if not lst:
        ail = _ailleurs(r)
        bouton = ""
        if ail and set(r["familles"]) != set(CO.toutes_familles()):
            bouton = (f'<button type="button" class="btn sm"{BB._sel({"familles": _joint(CO.toutes_familles())})}>{C.icon("search")}'
                      f'<span>Chercher dans toutes les familles · {C.fr(len(ail), 0)} profilé{"s" if len(ail) > 1 else ""}</span></button>')
        return (f'<div class="bib-vide bib-vide-p">{C.icon("search")}<b>{C.esc(CO.MESSAGE_VIDE)}</b>'
                f'<span>{C.esc(CW._raisons_vide(r))}</span>{bouton}</div>'), 0
    cols = CW.colonnes_affichees(r, v)
    n = len(lst)
    montres = min(r["lignes"] or n, n)
    ouvert = v["p"]["nom"] if v["p"] else None
    i_o = v["noms"].index(ouvert) if ouvert in v["noms"] else -1
    leger = CW._plus_leger(lst)["nom"] if CW._bornes_actives(r) else None
    lignes = CO.lignes_tableau(lst, cols)
    fa = r["col_famille"]
    corps = "".join(_ligne(lst[i], lignes[i], cols, r["tri"], ouvert, leger, fa) for i in range(montres))
    if i_o >= montres:
        saut = i_o - montres
        corps += (f'<tr class="saut"><td colspan="{len(cols) + 1 + int(fa)}">… {saut} ligne{"s" if saut > 1 else ""} …</td></tr>'
                  + _ligne(lst[i_o], lignes[i_o], cols, r["tri"], ouvert, leger, fa))
    return f'<table class="bib-tab bib-profils">{_entetes(cols, r["tri"], r["decroissant"], fa)}<tbody>{corps}</tbody></table>', montres


# ================================================================================================ l'aperçu (la bande)
def _val(p: Dict, c: str) -> str:
    """Une propriété écrite comme la fiche du catalogue (« — » si absente)."""
    return CAT.formater(p.get(c), c)


def _axes(p: Dict) -> str:
    """Les propriétés principales sur les deux axes : A, puis I, W_el, W_pl et i en y-y et en z-z (chacune avec son
    unité) ; les axes principaux u-v d'une cornière ; I_t et W_t d'un creux."""
    lignes = ""
    for nom, cy, cz in AXES_APERCU:
        u = C.esc(CAT.UNITE.get(cy, ""))
        lignes += (f'<tr><th>{C.symb_math(nom)}</th><td>{C.esc(_val(p, cy))}</td><td>{C.esc(_val(p, cz))}</td>'
                   f'<td class="u">{u}</td></tr>')
    tete = '<tr><th></th><th>y-y</th><th>z-z</th><th class="u"></th></tr>'
    plus = ""
    forme = F.FAMILLES[p["famille"]]["forme"]
    if forme == "L":
        plus = (f'<div class="bib-pf-l">Axes principaux : I<sub>u</sub> = {C.esc(_val(p, "Iu"))}{NBSP}cm⁴ · '
                f'I<sub>v</sub> = {C.esc(_val(p, "Iv"))}{NBSP}cm⁴ · α = {C.esc(_val(p, "alpha_deg"))}°</div>')
    elif F.FAMILLES[p["famille"]]["groupe"] == "creux":
        plus = (f'<div class="bib-pf-l">Torsion : I<sub>t</sub> = {C.esc(_val(p, "It"))}{NBSP}cm⁴ · '
                f'W<sub>t</sub> = {C.esc(_val(p, "Wt"))}{NBSP}cm³</div>')
    return (f'<div class="bib-pf-a"><span>A = <b>{C.esc(_val(p, "A"))}</b>{NBSP}cm²</span>'
            f'<span>m = <b>{C.esc(_val(p, "masse"))}</b>{NBSP}kg/m</span></div>'
            f'<table class="bib-pf-t"><thead>{tete}</thead><tbody>{lignes}</tbody></table>{plus}')


def _norme_txt(p: Dict) -> str:
    """Sous le nom du profilé (l'aperçu, la fiche) : la norme de ses dimensions et sa série — PAS le libellé de sa
    famille, que son nom dit déjà (retour du propriétaire, 01/12/2026)."""
    serie = "série courante" if p.get("courant") else "série peu courante"
    return f'{C.esc(F.FAMILLES[p["famille"]]["norme"])} · {serie}'


def _bouton_agrandir(actif: bool = True) -> str:
    """« Agrandir la fiche » (le volet de js/biblio.js) ; au téléphone, « Fiche » (css/bibliotheque-acier.css)."""
    return (f'<button type="button" class="btn bib-pf-ag" data-pourquoi="1" aria-label="{TEXTE_AGRANDIR}"{"" if actif else " disabled"}>'
            f'{C.icon("maximize-2")}<span class="bib-pf-lg">{TEXTE_AGRANDIR}</span><span class="bib-pf-ct">Fiche</span></button>')


def _apercu(p: Dict, r: Dict, lst: Sequence[Dict]) -> str:
    """L'aperçu du profilé choisi : son nom et sa masse, la norme de ses dimensions et sa série (ni le libellé de la
    famille, que le nom dit, ni la ligne des dimensions, que le dessin coté et la fiche donnent : retour du propriétaire,
    01/12/2026) ; sa section dessinée avec ses axes et toutes ses cotes ; ses propriétés principales ; « Agrandir la
    fiche » ; le plus léger qui satisfait les filtres quand une borne est posée (on CHOISIT parmi les masses de la
    liste)."""
    vig = f'<span class="bib-vig" aria-hidden="true">{CW._dessin(lambda: D.vignette("bib_vig", p), "")}</span>'
    leger_html = ""
    if CW._bornes_actives(r):
        leger = CW._plus_leger(lst)
        if leger["nom"] == p["nom"]:
            leger_html = f'<div class="bib-leger"><i class="mk">★</i><span>{C.esc(ecrite(p["nom"]))} est le plus léger qui satisfait les filtres.</span></div>'
        else:
            leger_html = (f'<div class="bib-leger"><i class="mk">★</i><span>Le plus léger qui satisfait les filtres : <b>{C.esc(ecrite(leger["nom"]))}</b>'
                          f'{NBSP}·{NBSP}{CW._masse(leger["masse"])}{NBSP}kg/m</span>'
                          f'<button type="button" class="btn sm"{BB._sel({"profil": leger["nom"]})}>Ouvrir {C.esc(ecrite(leger["nom"]))}</button></div>')
    dessin = CW._dessin(lambda: D.section("bib_apr", p, complet=True, k=K_APERCU), "")
    return (f'<div class="bib-pf" data-forme="{C.esc(F.FAMILLES[p["famille"]]["forme"])}">'
            f'<div class="bib-pf-h">{vig}<div class="bib-pf-n"><b class="bib-val">{C.esc(ecrite(p["nom"]))}<small>{CW._masse(p["masse"])}{NBSP}kg/m</small></b>'
            f'<span class="bib-pf-f">{_norme_txt(p)}</span></div>{_bouton_agrandir()}</div>'
            f'<div class="bib-pf-des" role="img" aria-label="Section {C.esc(ecrite(p["nom"]))} cotée">{dessin}</div>'
            f'<div class="bib-pf-p">{_axes(p)}</div>{leger_html}</div>')


def _apercu_vide(r: Dict) -> str:
    return (f'<div class="bib-pf bib-pf-vide"><div class="bib-pf-h"><span class="bib-vig vide" aria-hidden="true">{C.icon("search")}</span>'
            f'<div class="bib-pf-n"><b class="bib-val">—<small></small></b><span class="bib-pf-f">Aucun profilé</span>'
            f'<span class="bib-pf-d">{C.esc(CO.MESSAGE_VIDE)} {C.esc(CW._raisons_vide(r))}</span></div>{_bouton_agrandir(False)}</div></div>')


# ================================================================================================ la fiche agrandie
# Une propriété qu'un profilé ne porte PAS est dite, avec sa raison, plutôt que tue : (groupes de familles, clé, raison).
# La raison est une phrase de l'écran ; les méthodes qu'elle cite sont celles de acier/profiles/familles.calculer.
ABSENTES = (
    (("I/H", "U", "L"), "Wt", "sans objet : section ouverte (le module de torsion W_t est celui des profils creux)"),
    (("L",), "Avz", "non donnée pour une cornière : l'EN 1993-1-1 §6.2.6(3) ne la définit pas pour cette forme"),
    (("L",), "Avy", "non donnée pour une cornière : l'EN 1993-1-1 §6.2.6(3) ne la définit pas pour cette forme"),
    (("L",), "Iw", "non définie : gauchissement secondaire d'une cornière négligé, comme dans les catalogues"),
    (("I/H", "creux"), "y_s", "confondu avec le centre de gravité : section à deux axes de symétrie"),
    (("I/H", "creux"), "z_s", "confondu avec le centre de gravité : section à deux axes de symétrie"),
    (("L",), "y_s", "non calculé : le centre de cisaillement d'une cornière est à la rencontre des lignes moyennes des ailes"),
    (("L",), "z_s", "non calculé : le centre de cisaillement d'une cornière est à la rencontre des lignes moyennes des ailes"),
)
ABSENTE_TUBE_ROND = "sans objet : un tube rond n'a qu'une paroi, son élancement est d/t (ligne c_f/t_f)"


def absentes(p: Dict) -> List[Tuple[str, str, str]]:
    """Les propriétés de la fiche que ce profilé ne porte pas, avec leur raison : [(groupe de la fiche, clé, raison)] —
    seulement celles qu'on chercherait pour sa famille (W_t d'un IPE, I_w et A_v d'une cornière, le centre de
    cisaillement d'une section symétrique, c_w/t_w d'un tube rond), jamais les dimensions d'une autre famille."""
    groupe = F.FAMILLES[p["famille"]]["groupe"]
    out = []
    for groupes, cle, raison in ABSENTES:
        if groupe in groupes and p.get(cle) is None:
            out.append((CAT.GROUPE_DE[cle], cle, raison))
    if F.FAMILLES[p["famille"]]["forme"] == "creux_rond" and p.get("cw_tw") is None:
        out.append((CAT.GROUPE_DE["cw_tw"], "cw_tw", ABSENTE_TUBE_ROND))
    return out


def _ligne_absente(c: str, raison: str) -> str:
    """Une propriété absente dans la fiche : son symbole, « — », sa raison (la classe « x » : elle ne compte pas parmi
    les propriétés que le profilé porte)."""
    return f'<tr class="x"><td class="s x">{CW.symbole(c)}</td><td class="n">—</td><td class="rg">{C.symb_math(raison)}</td></tr>'


def _sources_profils(p: Optional[Dict], complet: bool = False) -> List[str]:
    """Les sources : sous le tableau, une ligne (le fichier, sa version, la norme des dimensions du profilé ouvert) ;
    dans la fiche (``complet``), le calcul des propriétés et leur contrôle croisé en plus (méta du catalogue)."""
    m = CO.methode_et_sources()
    tete = (f"Catalogue du bureau : {C.esc(m['fichier'])}, version {C.esc(str(m['version']))} du {C.esc(CW._date(m['date']))}, "
            f"{C.fr(m['nombre'], 0)} profilés")
    if p is not None:
        tete += f" · dimensions {C.esc(p['famille'])} : {C.esc(F.FAMILLES[p['famille']]['norme'])}"
    out = [tete]
    if complet:
        out += [f"Propriétés : {C.esc(m['calcul'])}", f"Contrôle : {C.esc(m['controle'])}"]
    return out


def _fiche_profil(p: Dict, r: Dict) -> str:
    """La fiche AGRANDIE (le volet) : sous son nom, la norme et la série (comme l'aperçu) ; à gauche la section en grand
    avec toutes ses cotes (pas de ligne des dimensions : le dessin et le groupe « Dimensions » les donnent) et l'aperçu
    des propriétés principales ; à droite TOUTES ses propriétés groupe par groupe (``CO.fiche``, la fiche de
    l'écran), chacune avec la formule qui la donne (``CW.formules``, les valeurs du profilé substituées) ou sa définition,
    et, dans son groupe, chaque propriété ABSENTE avec sa raison (``absentes``) ; la méthode de I_t, la remarque propre au
    profilé (``note`` du catalogue), les sources."""
    fx = {li["cle"]: li for _t, lignes in CW.formules(p) for li in lignes}
    fil = {f["cle"]: f for f in r["filtres"] if f["cle"] and (f["min"] is not None or f["max"] is not None)}
    manque: Dict[str, List[Tuple[str, str]]] = {}
    for g, c, raison in absentes(p):
        manque.setdefault(g, []).append((c, raison))
    lignes = ""
    for g, props in CO.fiche(p):
        lignes += f'<tr class="g"><td colspan="3">{C.esc(g)}</td></tr>'
        for c, _lib, val, unite, aide in props:
            f = fx.get(c)
            if f and len(f["parts"]) > 1:
                regle = " = ".join(C.symb_math(x) for x in f["parts"][1:])
                if f.get("note"):
                    regle += " · " + C.symb_math(f["note"])
            else:
                regle = C.esc(aide)
            borne = f' <span class="bib-fil">filtre : {_texte_filtre(fil[c])}</span>' if c in fil else ""
            u = f' <span class="u">{C.esc(unite)}</span>' if unite else ""
            lignes += (f'<tr{" class=" + chr(34) + "f" + chr(34) if borne else ""}><td class="s">{CW.symbole(c)}</td>'
                       f'<td class="n">{C.esc(val)}{u}</td><td class="rg">{regle}{borne}</td></tr>')
        lignes += "".join(_ligne_absente(c, raison) for c, raison in manque.pop(g, []))
    for g, cles in manque.items():                 # (un groupe sans aucune propriété présente : dit quand même)
        lignes += f'<tr class="g"><td colspan="3">{C.esc(g)}</td></tr>' + "".join(_ligne_absente(c, raison) for c, raison in cles)
    notes = ""
    if CO.methode_it(p):
        notes += f'<div class="bib-src">{C.icon("info")}<span>I<sub>t</sub> : {C.esc(CW._methode_txt(CO.methode_it(p)))}.</span></div>'
    if p.get("note"):
        notes += f'<div class="bib-av bib-pf-note">{C.icon("info")}<span>{C.esc(ecrite(p["nom"]))} : {C.symb_math(p["note"])}.</span></div>'
    sources = _sources_profils(p, complet=True)
    dessin = CW._dessin(lambda: D.section("bib_sec", p, complet=True), "")
    return (_acier()._tete_fiche(f'{C.esc(ecrite(p["nom"]))} · {CW._masse(p["masse"])}{NBSP}kg/m', _norme_txt(p))
            + f'<div class="bib-pq-b bib-pfx"><div class="bib-pfx-g"><div class="bib-pq-des">{dessin}</div>'
            f'<div class="bib-pf-p">{_axes(p)}</div>{notes}</div>'
            f'<div class="bib-pfx-d"><table class="bib-pq-t bib-fiche"><tbody>{lignes}</tbody></table>'
            f'<div class="bib-pq-s">{BB._sources(*sources)}</div></div></div>')


# ================================================================================================ la rubrique
def rendre(params: Dict, hote: str) -> Dict:
    """La rubrique « Profilés » pour ces paramètres (``consulter`` de api_web/biblio_acier.py l'appelle)."""
    A = _acier()
    L, r = _lire_profils(params)
    v = CW._vue(r)
    p, lst = v["p"], v["liste"]
    tableau, montres = _tableau_profils(r, v)
    barre = _barre_profils(r, len(lst), montres)
    if p is not None:
        L.out["profil"] = p["nom"]
    else:
        L.out.pop("profil", None)
    sources = _sources_profils(p)
    if p is None:
        pourquoi = A._tete_fiche("Aucun profilé", C.esc(CO.MESSAGE_VIDE)) + '<div class="bib-pq-b"></div>'
        fiche = A._fiche("Aucun profilé", "m", None, "kg/m", L.out, [{"symbole": "—", "nom": CO.MESSAGE_VIDE, "valeur": "—", "unite": "", "regle": CW._raisons_vide(r)}],
                         [BB._texte_brut(s) for s in sources], texte="—")
        return {"titre": "Profilés", "barre": barre, "tableau": tableau, "bande": _apercu_vide(r), "pourquoi": pourquoi,
                "sources": BB._sources(*sources), "fiche": fiche, "params": L.out, "message": L.message()}
    phrase = f"{C.esc(D.legende(p))} — " + " · ".join(
        f"{CW.symbole(c)} = {CAT.formater(p[c], c)}{NBSP}{C.esc(CAT.UNITE.get(c, ''))}" for c in ("A", "Iy", "Wpl_y", "Iz") if p.get(c) is not None)
    termes = [{"symbole": BB._texte_brut(CW.symbole(c)), "nom": CO.entete(c), "valeur": p[c], "unite": u, "regle": "catalogue du bureau (acier/donnees/profiles.json)"}
              for _g, props in CO.fiche(p) for c, _lib, _val, u, _a in props]
    fiche = A._fiche(f"Profilé {ecrite(p['nom'])}", "m", p["masse"], "kg/m", L.out, termes, [BB._texte_brut(s) for s in sources],
                     texte=CW._masse(p["masse"]), phrase=phrase)
    return {"titre": "Profilés", "barre": barre, "tableau": tableau, "bande": _apercu(p, r, lst), "pourquoi": _fiche_profil(p, r),
            "sources": BB._sources(*sources), "fiche": fiche, "params": L.out, "message": L.message()}
