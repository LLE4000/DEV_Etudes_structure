# -*- coding: utf-8 -*-
"""La rubrique « PROFILÉS » de la Bibliothèque Acier (docs/site/BIBLIOTHEQUES.md § 2.3 ; refonte du 01/12/2026, simplifiée
le 31/12/2026) : le CATALOGUE DES PROFILÉS sur la largeur, un aperçu du profilé choisi et sa fiche agrandie.

- La BARRE : la recherche, le nombre de profilés ; puis les familles en pastilles, groupe par groupe
  (``FAMILLES_DEFAUT`` cochées à l'ouverture). Un clic sur un en-tête du tableau trie, un second renverse.
- Le TABLEAU : les colonnes qui tiennent dans le cadre (``COLONNES`` ; un cadre étroit en montre moins, la fiche les
  donne toutes) ; la liste, les cellules et les raisons d'un tableau vide sont celles du module « Catalogue des
  profilés » (api_web/catalogue.py). Une ligne se choisit au clic, au clavier (flèches, Entrée : js/biblio.js) ou au doigt.
- L'APERÇU (la bande) : le profilé EXACT — désignation, masse, norme et série, sa section dessinée avec ses axes et
  TOUTES ses cotes (api_web/dessin_catalogue.section, ``complet``), A, I_t, I, W_el, W_pl et i sur les deux axes (u-v d'une
  cornière, W_t d'un creux) ; « Agrandir la fiche ». Au PC il est à côté du tableau, à la tablette dessous, au
  téléphone une bande compacte qui reste au bas de l'écran (css/bibliotheque-acier.css).
- La FICHE AGRANDIE (le volet de js/biblio.js) : le dessin en grand, puis TOUTES les propriétés groupe par groupe avec
  leur formule (``CW.formules``, valeurs substituées) ou leur définition, les propriétés absentes ou sans objet DITES
  (``absentes``), la méthode de I_t, la remarque propre au profilé (``note`` du catalogue), les sources.

Aucune valeur n'est écrite ici (R2, R3) : les nombres viennent de acier/donnees/profiles.json, ce fichier CHOISIT et MET
EN FORME. Les briques communes aux trois rubriques de l'acier (``_tete_fiche``, ``_fiche``) sont celles de
api_web/biblio_acier.py, lues à l'appel (ce module-ci y est importé) ; les paramètres et les briques HTML, celles de la
Bibliothèque Béton armé (api_web/biblio_beton.py).

L'adresse garde familles, recherche, tri, ordre, lignes et profil. Les réglages retirés le 31/12/2026 (séries courantes,
filtres numériques, choix des colonnes) ne se lisent plus : une adresse qui les porte s'ouvre sans eux — des filtres, elle
le dit : la liste n'est plus bornée — et le module « Catalogue des profilés » les garde.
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
ORDRES = ("croissant", "decroissant")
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
# les colonnes du tableau : les cotes, la masse, l'aire et l'axe fort — ce qui tient dans le cadre sans défiler ; l'axe
# faible, i et I_t sont dans l'aperçu de la ligne choisie, tout le reste dans sa fiche
COLONNES = ("h", "b", "tw", "tf", "masse", "A", "Avz", "Iy", "Wel_y", "Wpl_y")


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
    if any(b.get(f"f{i}") and any(str(b.get(f"{m}{i}") or "").strip() for m in ("min", "max")) for i in (1, 2, 3)):
        L._dit("filtres", "ignorés : la Bibliothèque n'en a plus, la liste est entière")
    tri = L.choix("tri", ("",) + COLONNES, "")
    ordre = L.choix("ordre", ORDRES, ORDRES[0])
    lignes = L.choix("lignes", CW.LIGNES, CW.LIGNES_DEFAUT)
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
    r = {"familles": fams, "recherche": rech, "filtres": [], "courants": False, "persos": [], "tri": tri,
         "decroissant": ordre == "decroissant", "colonnes": COLONNES, "fiche": profil, "compare": [], "lignes": lignes}
    return L, r


# ================================================================================================ la barre
def _puce(texte: str, valeur: str, on: bool, titre: str = "") -> str:
    """Une pastille ; ``valeur`` : ce qu'un clic règle."""
    t = f' title="{C.esc(titre)}"' if titre else ""
    return (f'<button type="button" class="fchip{" on" if on else ""}" data-valeur="{C.esc(valeur)}" aria-pressed="{"true" if on else "false"}"{t}>'
            f'<span class="bib-pt">{texte}</span></button>')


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


def _barre_profils(r: Dict, n: int) -> str:
    """La barre : la recherche et le nombre de profilés ; puis les familles."""
    l1 = (f'<span class="bib-p bib-p-rech"><div class="field text bib-txt">{C.icon("search")}<input type="search" data-param="recherche" '
          f'value="{C.esc(r["recherche"])}" placeholder="HEA 100 · IPE 750 · L 50" maxlength="{RECHERCHE_MAX}" spellcheck="false" '
          'autocomplete="off" aria-label="Rechercher un profilé"></div></span>'
          f'<span class="bib-compte" aria-live="polite">{C.fr(n, 0)} profilé{"s" if n > 1 else ""}</span>')
    return BB._barre(l1, _puces_familles(r["familles"]))


# ================================================================================================ le tableau
def _entetes(cols: Sequence[str], tri: str, desc: bool) -> str:
    """Les en-têtes : un clic trie par la colonne (un second clic renverse l'ordre) ; « Profilé » revient à l'ordre du
    catalogue. La définition au survol (celle du catalogue)."""
    th = f'<th class="nm"{BB._sel({"tri": ""})} title="Profilé — un clic : l\'ordre du catalogue">Profilé</th>'
    for c in cols:
        on = c == tri
        fl = f'<i>{"↓" if desc else "↑"}</i>' if on else ""
        ordre = ("croissant" if desc else "decroissant") if on else "croissant"
        aide = CAT.AIDE_COLONNES.get(c, "")
        titre = CO.entete(c) + (" — " + aide if aide else "") + " — un clic trie par cette colonne"
        th += (f'<th class="n c-{c}{" on" if on else ""}"{BB._sel({"tri": c, "ordre": ordre})} title="{C.esc(titre)}">'
               f'<span class="s">{CW.symbole(c)}{fl}</span><span class="u">{C.esc(CAT.UNITE.get(c, "")) or "&nbsp;"}</span></th>')
    return f"<thead><tr>{th}</tr></thead>"


def _ligne(p: Dict, ligne: Dict, cols: Sequence[str], tri: str, ouvert: Optional[str]) -> str:
    on = p["nom"] == ouvert
    tds = "".join(f'<td class="c-{c}{" tri" if c == tri else ""}">{CW._valeur(ligne[CO.entete(c)], c)}</td>' for c in cols)
    return (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"profil": p["nom"]})}>'
            f'<th class="nm{" cur" if on else ""}">{C.esc(ecrite(p["nom"]))}</th>{tds}</tr>')


VIDE = "Aucun profilé : élargir les familles ou la recherche."


def _ailleurs(r: Dict) -> List[Dict]:
    """Les profilés que la recherche trouverait dans TOUTES les familles : un tableau vide parce que la famille cherchée
    n'est pas cochée (« HD 400 » dans les familles par défaut) se répare d'un clic."""
    if not r["recherche"].strip():
        return []
    return CO.liste(CO.toutes_familles(), r["recherche"], [], False, [], "", False)


def _tableau_profils(r: Dict, v: Dict) -> str:
    """Le tableau des profilés (la liste du catalogue) : au plus ``lignes`` lignes, le profilé ouvert toujours montré ; la
    dernière ligne dit combien il en reste, et un clic les montre."""
    lst = v["liste"]
    if not lst:
        ail = _ailleurs(r)
        bouton = ""
        if ail and set(r["familles"]) != set(CO.toutes_familles()):
            bouton = (f'<button type="button" class="btn sm"{BB._sel({"familles": _joint(CO.toutes_familles())})}>{C.icon("search")}'
                      f'<span>Chercher dans toutes les familles · {C.fr(len(ail), 0)} profilé{"s" if len(ail) > 1 else ""}</span></button>')
        return (f'<div class="bib-vide bib-vide-p">{C.icon("search")}<b>{C.esc(VIDE)}</b>'
                f'<span>{C.esc(CW._raisons_vide(r))}</span>{bouton}</div>')
    cols = v["cols"]
    n = len(lst)
    montres = min(r["lignes"] or n, n)
    ouvert = v["p"]["nom"] if v["p"] else None
    i_o = v["noms"].index(ouvert) if ouvert in v["noms"] else -1
    lignes = CO.lignes_tableau(lst, cols)
    corps = "".join(_ligne(lst[i], lignes[i], cols, r["tri"], ouvert) for i in range(montres))
    if i_o >= montres:
        corps += _ligne(lst[i_o], lignes[i_o], cols, r["tri"], ouvert)
    reste = n - montres - (i_o >= montres)
    if reste:
        corps += (f'<tr class="saut"{BB._sel({"lignes": 0})}><td colspan="{len(cols) + 1}">{C.fr(reste, 0)} autre{"s" if reste > 1 else ""} '
                  f'profilé{"s" if reste > 1 else ""} — les montrer</td></tr>')
    return f'<table class="bib-tab bib-profils">{_entetes(cols, r["tri"], r["decroissant"])}<tbody>{corps}</tbody></table>'


# ================================================================================================ l'aperçu (la bande)
def _val(p: Dict, c: str) -> str:
    """Une propriété écrite comme la fiche du catalogue (« — » si absente)."""
    return CAT.formater(p.get(c), c)


def _axes(p: Dict) -> str:
    """Les propriétés principales : A, m et I_t, puis I, W_el, W_pl et i en y-y et en z-z (chacune avec son unité) ; les
    axes principaux u-v d'une cornière ; W_t d'un creux."""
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
        plus = f'<div class="bib-pf-l">Torsion : W<sub>t</sub> = {C.esc(_val(p, "Wt"))}{NBSP}cm³</div>'
    return (f'<div class="bib-pf-a"><span>A = <b>{C.esc(_val(p, "A"))}</b>{NBSP}cm²</span>'
            f'<span>m = <b>{C.esc(_val(p, "masse"))}</b>{NBSP}kg/m</span>'
            f'<span>I<sub>t</sub> = <b>{C.esc(_val(p, "It"))}</b>{NBSP}cm⁴</span></div>'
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


def _apercu(p: Dict) -> str:
    """L'aperçu du profilé choisi : son nom et sa masse, la norme de ses dimensions et sa série (ni le libellé de la
    famille, que le nom dit, ni la ligne des dimensions, que le dessin coté et la fiche donnent : retour du propriétaire,
    01/12/2026) ; sa section dessinée avec ses axes et toutes ses cotes ; ses propriétés principales ; « Agrandir la
    fiche »."""
    vig = f'<span class="bib-vig" aria-hidden="true">{CW._dessin(lambda: D.vignette("bib_vig", p), "")}</span>'
    dessin = CW._dessin(lambda: D.section("bib_apr", p, complet=True, k=K_APERCU), "")
    return (f'<div class="bib-pf" data-forme="{C.esc(F.FAMILLES[p["famille"]]["forme"])}">'
            f'<div class="bib-pf-h">{vig}<div class="bib-pf-n"><b class="bib-val">{C.esc(ecrite(p["nom"]))}<small>{CW._masse(p["masse"])}{NBSP}kg/m</small></b>'
            f'<span class="bib-pf-f">{_norme_txt(p)}</span></div>{_bouton_agrandir()}</div>'
            f'<div class="bib-pf-des" role="img" aria-label="Section {C.esc(ecrite(p["nom"]))} cotée">{dessin}</div>'
            f'<div class="bib-pf-p">{_axes(p)}</div></div>')


def _apercu_vide() -> str:
    """Aucun profilé dans la liste : la raison se lit à la place du tableau."""
    return (f'<div class="bib-pf bib-pf-vide"><div class="bib-pf-h"><span class="bib-vig vide" aria-hidden="true">{C.icon("search")}</span>'
            f'<div class="bib-pf-n"><b class="bib-val">—<small></small></b><span class="bib-pf-f">Aucun profilé</span></div>'
            f'{_bouton_agrandir(False)}</div></div>')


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
    tete = (f"Catalogue du bureau, version {C.esc(str(m['version']))} du {C.esc(CW._date(m['date']))}, "
            f"{C.fr(m['nombre'], 0)} profilés")
    if p is not None:
        tete += f" · dimensions {C.esc(p['famille'])} : {C.esc(F.FAMILLES[p['famille']]['norme'])}"
    out = [tete]
    if complet:
        out += [f"Propriétés : {C.esc(m['calcul'])}", f"Contrôle : {C.esc(m['controle'])}"]
    return out


def _fiche_profil(p: Dict) -> str:
    """La fiche AGRANDIE (le volet) : sous son nom, la norme et la série (comme l'aperçu) ; à gauche la section en grand
    avec toutes ses cotes (pas de ligne des dimensions : le dessin et le groupe « Dimensions » les donnent) et l'aperçu
    des propriétés principales ; à droite TOUTES ses propriétés groupe par groupe (``CO.fiche``, la fiche de
    l'écran), chacune avec la formule qui la donne (``CW.formules``, les valeurs du profilé substituées) ou sa définition,
    et, dans son groupe, chaque propriété ABSENTE avec sa raison (``absentes``) ; la méthode de I_t, la remarque propre au
    profilé (``note`` du catalogue), les sources."""
    fx = {li["cle"]: li for _t, lignes in CW.formules(p) for li in lignes}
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
            u = f' <span class="u">{C.esc(unite)}</span>' if unite else ""
            lignes += f'<tr><td class="s">{CW.symbole(c)}</td><td class="n">{C.esc(val)}{u}</td><td class="rg">{regle}</td></tr>'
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
    tableau = _tableau_profils(r, v)
    barre = _barre_profils(r, len(lst))
    if p is not None:
        L.out["profil"] = p["nom"]
    else:
        L.out.pop("profil", None)
    sources = _sources_profils(p)
    if p is None:
        pourquoi = A._tete_fiche("Aucun profilé", C.esc(VIDE)) + '<div class="bib-pq-b"></div>'
        fiche = A._fiche("Aucun profilé", "m", None, "kg/m", L.out, [{"symbole": "—", "nom": VIDE, "valeur": "—", "unite": "", "regle": CW._raisons_vide(r)}],
                         [BB._texte_brut(s) for s in sources], texte="—")
        return {"titre": "Profilés", "barre": barre, "tableau": tableau, "bande": _apercu_vide(), "pourquoi": pourquoi,
                "sources": BB._sources(*sources), "fiche": fiche, "params": L.out, "message": L.message()}
    phrase = f"{C.phrase(D.legende(p))} — " + " · ".join(
        f"{CW.symbole(c)} = {CAT.formater(p[c], c)}{NBSP}{C.esc(CAT.UNITE.get(c, ''))}" for c in ("A", "Iy", "Wpl_y", "Iz") if p.get(c) is not None)
    termes = [{"symbole": BB._texte_brut(CW.symbole(c)), "nom": CO.entete(c), "valeur": p[c], "unite": u, "regle": "catalogue du bureau"}
              for _g, props in CO.fiche(p) for c, _lib, _val, u, _a in props]
    fiche = A._fiche(f"Profilé {ecrite(p['nom'])}", "m", p["masse"], "kg/m", L.out, termes, [BB._texte_brut(s) for s in sources],
                     texte=CW._masse(p["masse"]), phrase=phrase)
    return {"titre": "Profilés", "barre": barre, "tableau": tableau, "bande": _apercu(p), "pourquoi": _fiche_profil(p),
            "sources": BB._sources(*sources), "fiche": fiche, "params": L.out, "message": L.message()}
