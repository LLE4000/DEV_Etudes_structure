# -*- coding: utf-8 -*-
"""La BIBLIOTHÈQUE BÉTON ARMÉ du site (docs/site/BIBLIOTHEQUES.md § 2.2) : une page, six rubriques, chacune un
TABLEAU complet à sélection et une FICHE RAPIDE (les paramètres allument la case, la bande sous le tableau donne la
valeur retenue, « Pourquoi ? » déplie la justification). Ce fichier n'est pas un module de calcul du registre (il ne
déclare ni MODULE ni PAGE : une consultation n'est pas une note) ; le routeur l'appelle par l'action « consulter »
(api_web/routeur.py), la page bibliotheque-beton (site/web/construire.py, page_bibliotheque) et, plus tard, le panneau
« Bibliothèque » d'une note (§ 2.4) appellent la même fonction : un seul HTML, deux hôtes.

    consulter(rubrique, params, hote="page") → {rubrique, titre, barre, tableau, bande, pourquoi, sources, fiche,
                                                  params, message}

Les valeurs viennent des moteurs (beton/donnees/ec2.py, beton/donnees/consultation.py, beton/armatures,
beton/bibliotheque/{aciers, enrobage, feu, ancrages}.py, beton/hourdis/catalogue.py), jamais d'ici ; les paramètres illisibles reprennent leur défaut et
``message`` le dit ; tout texte venu des paramètres est échappé.
"""
import html
import json
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from api_web import commun as C
from beton.armatures import moteur as AM
from beton.armatures import tableau as AT
from beton.bibliotheque import aciers as SA
from beton.bibliotheque import ancrages as AN
from beton.donnees import consultation as K
from beton.donnees import ec2 as EC
from beton import refus as RF  # (lot DH, étape 4, K4.5 : la valeur refusée, répétée)

BIBLIOTHEQUE = "beton"
TITRE = "Bibliothèque Béton armé"
PAGE = "bibliotheque-beton"
VERSION = "2026-11-10"       # la date des données de la bibliothèque : une fiche copiée dans une note dit quel moteur l'a rendue
# (clé, titre du menu, sous-titre du menu, icône)
RUBRIQUES = (
    ("betons", "Bétons", "Classes, résistances, déformations", "eprouvette-cube"),
    ("aciers", "Aciers", "Nuances, ductilité, treillis", "barre-ha"),
    ("sections", "Sections", "Sections et masses des armatures", "section-armee"),
    ("enrobages", "Enrobages", "Durabilité et feu", "enrobage-coin"),
    ("ancrages", "Ancrages", "Ancrages et recouvrements", "ancrage-crochet"),
    ("hourdis", "Hourdis", "Catalogues des fabricants", "dalle-alveolee"),
)
CLES = tuple(r[0] for r in RUBRIQUES)
NOMS = {r[0]: r[1] for r in RUBRIQUES}
RUBRIQUE_DEFAUT = "betons"
HOTES = ("page", "note")
NBSP = C.NBSP


# ================================================================================================ les paramètres
# le nom d'un paramètre dans un message : celui que son champ porte, jamais la clé de l'adresse (« « As_req » ramené dans… », « « phi » » ;
# lot DH, étape 5) — le bandeau de la page pose l'indice, comme pour un refus
NOMS_PARAMETRES = {"As_req": "A_s requis", "alpha_cc": "α_cc", "gamma_c": "γ_c", "gamma_s": "γ_s", "fyk": "f_yk", "rho1": "ρ_1", "phi": "Ø",
                   "phi_etrier": "Ø étrier", "phi_ext": "Ø nappe ext.", "dg": "Granulat", "delta_dev": "Δc_dev", "mu_fi": "μ_fi", "mu_voile": "μ_fi",
                   "l0_fi": "l_0,fi", "h_grand": "Grand côté h", "duree": "Durée", "epaisseur": "Épaisseur", "taux": "σ_sd / f_yd", "p": "Pression p", "Fv": "F_v,Ed",
                   "Ft": "F_t,Ed", "Fvg": "F_v,Ed,ser", "Ftg": "F_t,Ed,ser", "ks": "k_s", "mu": "μ", "longueur": "L", "bw": "b", "hw": "h", "nu": "ν",
                   "nt": "Travées"}
_RANG = re.compile(r"([A-Za-z]+)(\d)")
RANGS = {"L": "L_{}", "v": "charge {}", "a": "charge {}, début", "b": "charge {}, fin", "min": "filtre {}, min", "max": "filtre {}, max",
         "t": "charge {}, type", "s": "charge {}, sens", "f": "filtre {}"}


def nom_parametre(cle: str) -> str:
    m = _RANG.fullmatch(cle)
    if m and m.group(1) in RANGS:
        return RANGS[m.group(1)].format(m.group(2))
    return NOMS_PARAMETRES.get(cle, cle)


class Lecture:
    """La relecture des paramètres d'une rubrique : chaque paramètre illisible reprend son défaut, et le dit."""

    def __init__(self, params: Optional[Dict]):
        self.brut = params if isinstance(params, dict) else {}
        self.messages: List[str] = []
        self.out: Dict = {}

    def _dit(self, cle: str, pourquoi: str) -> None:
        self.messages.append(f"« {nom_parametre(cle)} » {pourquoi}")

    def choix(self, cle: str, permis: Sequence, defaut):
        v = self.brut.get(cle, defaut)
        if v is None:
            v = defaut
        # une valeur numérique proposée (Ø, f_yk, γ, ρ1) se reconnaît aussi écrite en texte (« 1 », « 1,0 », « 1.0 »),
        # jamais avec un tiret bas (« 1_6 » n'est pas Ø 16 : audit du 28/11/2026, PBA-08)
        for p in permis:
            if v == p and type(v) is type(p):
                self.out[cle] = p
                return p
            if not isinstance(p, str) and not isinstance(p, bool) and not isinstance(v, bool) and "_" not in str(v):
                try:
                    if float(str(v).replace(",", ".")) == float(p):
                        self.out[cle] = p
                        return p
                except ValueError:
                    pass
        self._dit(cle, f"ignoré : {RF.repete(v, 40)} n'est pas proposé")
        self.out[cle] = defaut
        return defaut

    def nombre(self, cle: str, defaut: Optional[float], mini: float, maxi: float, entier: bool = False, vide=None):
        v = self.brut.get(cle, defaut)
        if v is None or (isinstance(v, str) and not v.strip()):
            self.out[cle] = vide if defaut is None else defaut
            return self.out[cle]
        try:
            # (audit du 28/11/2026, PBA-08) float() lit « 1_0 » comme 10 (les tirets bas de Python) : une faute de
            # frappe deviendrait un nombre ; elle est refusée, comme tout texte qui n'est pas un nombre
            if isinstance(v, bool) or "_" in str(v):
                raise ValueError
            x = float(str(v).replace(",", ".").replace(NBSP, "").replace(C.FINE, "").replace(" ", "").replace("\u2212", "-"))
            if not math.isfinite(x):
                raise ValueError
        except (ValueError, TypeError):
            self._dit(cle, f"ignoré : {RF.repete(v, 40)} n'est pas un nombre")
            self.out[cle] = defaut if defaut is not None else vide
            return self.out[cle]
        if x < mini or x > maxi:
            self._dit(cle, f"ramené dans {C.saisie(mini, 0, 2)} à {C.saisie(maxi, 0, 2)}")
            x = min(maxi, max(mini, x))
        if entier:
            # (audit du 28/11/2026, PBA-07) un champ entier (nombre de barres, de charges, de sommets) arrondit au plus
            # proche, la moitié vers le haut (round() de Python arrondit 2,5 à 2), et le DIT
            xi = int(math.floor(x + 0.5))
            if abs(x - xi) > 1e-9:
                self._dit(cle, f"arrondi à {xi} : un nombre entier est attendu")
            x = xi
        self.out[cle] = x
        return x

    def case(self, cle: str, defaut: bool = False) -> bool:
        v = self.brut.get(cle, defaut)
        if isinstance(v, str):
            v = v.strip().lower() in ("1", "true", "oui", "on", "vrai")
        self.out[cle] = bool(v)
        return self.out[cle]

    def message(self) -> Optional[str]:
        return " ; ".join(self.messages) if self.messages else None


# ================================================================================================ les briques HTML
def _th(sym: str, unite: str = "", titre: str = "", cls: str = "") -> str:
    t = f' title="{C.esc(titre)}"' if titre else ""
    u = f'<span class="u">{C.esc(unite)}</span>' if unite else ""
    return f'<th{(" class=" + chr(34) + cls + chr(34)) if cls else ""}{t}><span class="s">{C.symb_math(sym)}</span>{u}</th>'


def _sel(d: Dict) -> str:
    """L'attribut data-sel d'une case : les paramètres qu'un clic règle (JSON échappé)."""
    return f' data-sel="{C.esc(json.dumps(d, ensure_ascii=False))}"'


def _td(texte: str, sel: Optional[Dict] = None, cls: str = "", titre: str = "") -> str:
    t = f' title="{C.esc(titre)}"' if titre else ""
    return f'<td{(" class=" + chr(34) + cls + chr(34)) if cls else ""}{_sel(sel) if sel else ""}{t}>{texte}</td>'


def _tableau(thead: str, tbody: str, cls: str = "", axes: str = "") -> str:
    """Un tableau de la bibliothèque. ``axes`` (« lc », « l », « c ») : ce que représente sa sélection — la case allumée
    (td.cur) suffit, js/biblio.js surligne alors sa ligne et sa colonne (rowspan et colspan compris)."""
    a = f' data-axes="{axes}"' if axes else ""
    return f'<table class="bib-tab{(" " + cls) if cls else ""}"{a}><thead>{thead}</thead><tbody>{tbody}</tbody></table>'


_MATH = re.compile(r"<sub>|[α-ω]")


def _champ(cle: str, libelle: str, controle: str, aide: str = "") -> str:
    """Un paramètre de la barre : son libellé (en capitales, sauf un symbole — σ_sd ne devient pas Σ), l'aide ⓘ au
    survol, le contrôle. Sans libellé (une case à cocher), l'aide est dans la case elle-même. Des segments sont dans un ``<div>`` :
    cliquer un ``<label>`` presserait leur premier bouton (« Élément » choisissait la poutre)."""
    if not libelle:
        return f'<label class="bib-p bib-p-case">{controle}</label>'
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    cls = "bib-pl m" if _MATH.search(libelle) else "bib-pl"
    if "<" in libelle:      # (d'un seul tenant : le libellé est une boîte flexible, l'indice de « γ_s » s'y détachait de sa lettre)
        libelle = f"<bdi>{libelle}</bdi>"
    balise = "div" if "<button" in controle else "label"
    return f'<{balise} class="bib-p"><span class="{cls}">{libelle}{a}</span>{controle}</{balise}>'


def _select(cle: str, valeur, options: Sequence[Tuple]) -> str:
    opts = "".join(f'<option value="{C.esc(str(k))}"{" selected" if str(k) == str(valeur) else ""}>{C.esc(str(t))}</option>' for k, t in options)
    return f'<div class="field select"><select data-param="{C.esc(cle)}">{opts}</select>{C.icon("chevron-down")}</div>'


def _segments(cle: str, valeur, options: Sequence[Tuple]) -> str:
    bt = "".join(f'<button type="button"{" class=" + chr(34) + "on" + chr(34) if str(k) == str(valeur) else ""} data-valeur="{C.esc(str(k))}">{t}</button>'
                 for k, t in options)
    return f'<div class="seg" data-param="{C.esc(cle)}">{bt}</div>'


def _num(cle: str, valeur, unite: str = "", vide: str = "", nd: int = 0) -> str:
    """Un champ de nombre : la valeur GARDÉE, par l'écrivain des champs du site (``commun.valeur_champ`` : ses décimales, ``nd`` au
    moins, ses milliers) ; un texte illisible gardé tel que tapé."""
    v = valeur if isinstance(valeur, str) else C.valeur_champ(valeur, nd=nd)
    u = f'<span class="u">{unite}</span>' if unite else ""
    ph = f' placeholder="{C.esc(vide)}"' if vide else ""
    return f'<div class="field"><input data-param="{C.esc(cle)}" inputmode="decimal" value="{C.esc(v)}"{ph}>{u}</div>'


def _case(cle: str, valeur: bool, texte: str, aide: str = "") -> str:
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<span class="case bib-case"><input type="checkbox" data-param="{C.esc(cle)}"{" checked" if valeur else ""}><span>{texte}</span>{a}</span>'


def _barre(*lignes: str) -> str:
    return "".join(f'<div class="bib-barre-l">{li}</div>' for li in lignes if li)


def _bande(valeur: str, unite: str, symbole: str, nom: str, phrase: str, hote: str, avert: Sequence[str] = (), pourquoi: bool = True) -> str:
    """La bande sous le tableau : la valeur retenue en grand, son symbole et son nom, la phrase des paramètres, les
    avertissements, puis les boutons (« Pourquoi ? » ; dans une note : « Inclure dans la note », « Utiliser cette
    valeur »)."""
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    boutons = ""
    if pourquoi:
        boutons += f'<button type="button" class="btn" data-pourquoi="1">{C.icon("lightbulb")}<span>Pourquoi ?</span></button>'
    if hote == "note":
        boutons += (f'<button type="button" class="btn" data-inclure="fiche">{C.icon("file-plus-2")}<span>Inclure dans la note</span></button>'
                    f'<button type="button" class="btn" data-inclure="extrait">{C.icon("grid-2x2")}<span>Inclure l\'extrait du tableau</span></button>'
                    f'<button type="button" class="btn primary" data-utiliser="1">{C.icon("check")}<span>Utiliser cette valeur</span></button>')
    return (f'<div class="bib-bande-v"><b class="bib-val">{valeur}<small>{unite}</small></b>'
            f'<div class="bib-bande-t"><span class="bib-sym">{C.symb_math(symbole)}</span><span class="bib-nom">{nom}</span>'
            f'<span class="bib-phr">{phrase}</span></div></div>{av}<div class="bib-bande-b">{boutons}</div>')


DECIMALES = {"mm": 1, "MPa": 2, "GPa": 0, "‰": 2, "%": 1, "": 3, "mm²": 0, "mm²/m": 0, "kg/m": 3, "kg/m²": 2, "kg/m³": 0, "cm": 1, "barres/m": 2,
             "kN·m/m": 1, "kN/m": 1}


def _valeur_txt(v, unite: str, nd: int) -> str:
    """La valeur d'un terme telle que la justification l'écrit — et telle que la fiche la garde pour la note : « oui »
    ou « non », un nombre aux décimales de son unité (DECIMALES ; ``nd`` pour une unité inconnue ; un entier ou un
    grand nombre rond sans décimale), ou le texte tel quel."""
    if isinstance(v, bool):
        return "oui" if v else "non"
    if isinstance(v, (int, float)):
        d = DECIMALES.get(unite, nd)
        return C.fr(v, 0 if (isinstance(v, int) or (abs(v - round(v)) < 1e-9 and abs(v) >= 10)) else d)
    return str(v)


def _texte_brut(html_: str) -> str:
    """Une phrase de la bande (du HTML : <sub>, <b>) en texte pour la fiche : « Δc<sub>dev</sub> » devient « Δc_dev »,
    que la note PDF compose à son tour ; les autres balises tombent, les entités reviennent à leurs caractères."""
    t = re.sub(r"<sub>(.*?)</sub>", r"_\1", html_ or "")
    return html.unescape(re.sub(r"<[^>]+>", "", t)).strip()


def _pourquoi(titre: str, sous: str, termes: Sequence[Dict], sources: Sequence[str], avert: Sequence[str] = (), nd: int = 2) -> str:
    """La justification : une ligne par terme (symbole, nom, valeur, règle), les avertissements, les sources. Les
    décimales suivent l'unité (un mm au dixième, un coefficient au millième) ; ``nd`` pour une unité inconnue."""
    lignes = ""
    for t in termes:
        vt = C.esc(_valeur_txt(t["valeur"], t.get("unite", ""), nd))
        u = f' <span class="u">{C.esc(t.get("unite", ""))}</span>' if t.get("unite") else ""
        maj = ' class="maj"' if t["nom"].isupper() else ""
        lignes += (f'<tr{maj}><td class="s">{C.symb_math(t["symbole"])}</td><td class="nm">{C.phrase(t["nom"].capitalize() if t["nom"].isupper() else t["nom"])}</td>'
                   f'<td class="n">{vt}{u}</td><td class="rg">{C.phrase(t["regle"])}</td></tr>')
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    src = _sources(*sources)
    return (f'<div class="bib-pq-h"><div><b>{titre}</b><span>{sous}</span></div>'
            f'<button type="button" class="btn icon ghost" data-fermer-pourquoi="1" aria-label="Fermer">{C.icon("x")}</button></div>'
            f'<div class="bib-pq-b"><table class="bib-pq-t"><tbody>{lignes}</tbody></table>{av}<div class="bib-pq-s">{src}</div></div>')


def _sources(*textes: str) -> str:
    """Les sources d'une valeur : une ligne déjà composée (du HTML) se pose telle quelle ; un texte du moteur (« f_cd = α_cc · f_ck /
    γ_c ») reçoit les indices de ses symboles (``commun.phrase``)."""
    return "".join(f'<div class="bib-src">{C.icon("file-text")}<span>{t if "<" in t or "&" in t else C.phrase(t)}</span></div>' for t in textes if t)


def _fiche(titre: str, symbole: str, valeur, unite: str, params: Dict, termes: Sequence[Dict], sources: Sequence[str],
           extrait: Optional[Dict] = None, avertissements: Sequence[str] = (), texte: str = "", phrase: str = "", nd: int = 2) -> Dict:
    """La fiche figée que « Inclure dans la note » copie dans l'état d'une note (§ 2.5, api_web/fiches.py la relit) :
    tout ce qu'il faut pour la relire sans le moteur — la valeur (le nombre) et ``texte`` (la valeur telle que la bande
    l'affiche), la ``phrase`` des paramètres en texte, chaque ligne avec sa valeur écrite comme dans « Pourquoi ? »,
    les sources, l'extrait du tableau, et le moteur qui l'a rendue (VERSION)."""
    return {"titre": titre, "symbole": symbole, "valeur": valeur, "texte": texte, "unite": unite, "phrase": _texte_brut(phrase), "params": params,
            "lignes": [{"symbole": t["symbole"], "nom": t["nom"], "valeur": t["valeur"], "texte": _valeur_txt(t["valeur"], t.get("unite", ""), nd),
                        "unite": t.get("unite", ""), "regle": t["regle"]} for t in termes],
            "sources": list(sources), "avertissements": list(avertissements), "extrait": extrait, "moteur": f"{TITRE} {VERSION}"}


def _extrait(entetes: Sequence[str], lignes: Sequence[Sequence], case: Optional[Tuple[int, int]], titre: str, source: str) -> Dict:
    return {"titre": titre, "entetes": list(entetes), "lignes": [list(li) for li in lignes], "case": list(case) if case else None, "source": source}


def _mm(x: float) -> str:
    return C.fr(x, 0)


# ================================================================================================ les briques de la refonte
# Refonte du 01/12/2026 (docs/site/BIBLIOTHEQUES.md § 2.2, révision du 01/12/2026) : le TABLEAU choisit — une case règle
# ses paramètres et la commande qui répétait le tableau quitte la barre ; la barre garde ce qui change le calcul, le
# périmètre, les unités ou la recherche ; le reste va dans un menu près du tableau (« Options », « Hypothèses ») ; à côté
# du résultat, ses DONNÉES CLÉS ; au téléphone, le DÉTAIL sous la ligne choisie. Des briques NOUVELLES : celles du dessus
# ne changent ni de signature ni de comportement (l'Acier et les Autres les emploient).
def _th_sel(texte: str, sel: Dict, titre: str = "") -> str:
    """L'en-tête d'une ligne qui se clique : il règle les paramètres de la LIGNE seule (le Ø des sections, en gardant le
    nombre de barres ou l'espacement saisis hors du tableau)."""
    t = f' title="{C.esc(titre)}"' if titre else ""
    return f'<th class="nm"{_sel(sel)}{t}>{texte}</th>'


def _segments_grises(cle: str, valeur, options: Sequence[Tuple], inactifs: Optional[Dict] = None) -> str:
    """Des segments (``_segments``) dont certains sont grisés, la raison au survol : {valeur: raison}."""
    if not inactifs:
        return _segments(cle, valeur, options)
    bt = ""
    for k, t in options:
        on = ' class="on"' if str(k) == str(valeur) else ""
        dis = f' disabled title="{C.esc(inactifs[k])}"' if k in inactifs else ""
        bt += f'<button type="button"{on}{dis} data-valeur="{C.esc(str(k))}">{t}</button>'
    return f'<div class="seg" data-param="{C.esc(cle)}">{bt}</div>'


def _options(garde: str, titre: str, contenu: str, regles: int = 0, aide: str = "") -> str:
    """Un menu déroulant au bout de la barre, contre le tableau (la forme du menu « Colonnes » de l'acier : il reste
    ouvert d'une réponse à l'autre — js/biblio.js, data-garde — et se referme d'un clic dehors). ``regles`` : le nombre de
    réglages qui s'écartent de leur défaut, écrit sur le bouton : ce qui pèse sur le résultat se voit sans ouvrir."""
    n = f'<b class="bib-opt-n" title="{regles} réglage{"s" if regles > 1 else ""} hors défaut">{regles}</b>' if regles else ""
    t = f' title="{C.esc(aide)}"' if aide else ""
    return (f'<details class="bib-plus bib-opt" data-garde="{C.esc(garde)}"><summary class="btn sm"{t}>{C.icon("sliders-horizontal")}'
            f'<span>{titre}</span>{n}{C.icon("chevron-down")}</summary><div class="bib-plus-c bib-opt-c">{contenu}</div></details>')


def _cles(items: Sequence[Tuple]) -> str:
    """Les DONNÉES CLÉS de la sélection, posées à côté de son résultat : (symbole, valeur écrite, unité, légende) — la
    légende nomme la valeur ou dit sa base (tabulée, calculée, historique, fabricant). Un symbole vide : la légende seule."""
    corps = ""
    for s, v, u, leg in items:
        sym = f"<dt>{C.symb_math(s)}</dt>" if s else ""
        corps += (f'<div class="bib-cle">{sym}<dd><b>{v}</b>{(NBSP + "<small>" + C.esc(u) + "</small>") if u else ""}'
                  f'{("<i>" + leg + "</i>") if leg else ""}</dd></div>')
    return f'<dl class="bib-cles">{corps}</dl>' if corps else ""


def _bande_plus(bande: str, cles: str = "", boutons: str = "", base: str = "") -> str:
    """La bande de ``_bande`` (inchangée, une source) avec, juste après la valeur, ses données clés, en tête de ses
    boutons ceux de la rubrique (« Voir les variantes »…), et la BASE de la valeur sur la ligne de son symbole (posée
    après le nom, elle le faisait passer à la ligne à la tablette : la bande grandissait, le tableau défilait — le
    harnais l'a mesuré le 01/12/2026)."""
    if base:
        bande = bande.replace('</span><span class="bib-nom">', f'{_base(base)}</span><span class="bib-nom">', 1)
    if cles:
        i = min(j for j in (bande.find('<div class="bib-av">'), bande.find('<div class="bib-bande-b">')) if j >= 0)
        bande = bande[:i] + cles + bande[i:]
    if boutons:
        bande = bande.replace('<div class="bib-bande-b">', '<div class="bib-bande-b">' + boutons, 1)
    return bande


def _detail(colonnes: int, contenu: str) -> str:
    """Au TÉLÉPHONE, le détail de la sélection sous sa ligne — sans descendre tout le tableau : ce que la bande dira, et
    « Détail », qui ouvre la justification (« Pourquoi ? »). Caché sur un écran large : la bande y est à côté du tableau.
    Une ligne sans paramètre à régler (aucun data-sel) : le clavier passe dessus."""
    return (f'<tr class="bib-det"><td colspan="{colonnes}"><div class="bib-det-c"><span class="bib-det-t">{contenu}</span>'
            f'<button type="button" class="btn sm" data-pourquoi="1">{C.icon("lightbulb")}<span>Détail</span></button></div></td></tr>')


def _base(base: str) -> str:
    """La BASE d'une valeur dite à côté de son nom : tabulée, calculée, historique, fabricant."""
    return f'<span class="bib-base">{C.esc(base)}</span>'


# Demande du 31/12/2026 : « au-dessus on a plein d'options qui ne servent pas à grand chose parce que quand on clique sur une
# case, on a déjà toutes les valeurs ». La règle, la même pour toutes les rubriques (docs/site/BIBLIOTHEQUES.md, révision du
# 31/12/2026) : au-dessus d'un tableau, ce qui ouvre un AUTRE tableau (``_onglets``, ``_choix``) et ce qui y CHERCHE (une section
# requise, un effort, un nom) ; tous les autres CAS de la case se lisent dans sa fiche, chacun d'un clic (``_cas``).
def _choix(cle: str, valeur, options: Sequence[Tuple]) -> str:
    """Un choix de tableau, sans libellé : ses segments se lisent seuls (« appuis simples · 5.5 | continue · 5.6 »)."""
    return f'<div class="bib-p">{_segments(cle, valeur, options)}</div>'


def _onglets(cle: str, valeur, options: Sequence[Tuple], suite: str = "") -> str:
    """Les onglets d'une rubrique, en tête de sa barre ; ``suite`` : les autres choix de tableau, sur la même ligne."""
    return f'<div class="bib-onglets-l"><div class="bib-p bib-onglets">{_segments(cle, valeur, options)}</div>{suite}</div>'


def _lu(texte: str) -> str:
    """Au bout de la barre, le CAS que lit le tableau (« f_cd : α_cc = 1,0 · γ_c = 1,5 ») : il se choisit dans la fiche."""
    return f'<span class="bib-lu">{texte}</span>'


def _cas(titre: str, coin: str, colonnes: Sequence[Tuple[str, str]], lignes: Sequence[Tuple]) -> str:
    """TOUS LES CAS de la case choisie, à côté de son résultat : un petit tableau dont chaque valeur se clique — elle règle ses
    paramètres, et le tableau du dessus se lit pour ce cas. ``colonnes`` : (en-tête, aide au survol) ; ``lignes`` : (en-tête, aide,
    [(valeur écrite, paramètres réglés, choisie)]). Les valeurs viennent du moteur, comme celles du tableau."""
    def th(texte, aide):
        return f'<th{(" title=" + chr(34) + C.esc(aide) + chr(34)) if aide else ""}>{texte}</th>'
    corps = "".join(f"<tr>{th(tete, aide)}" + "".join(
        f'<td><button type="button"{_sel(sel)} aria-pressed="{"true" if on else "false"}">{v}</button></td>' if sel else f"<td>{v}</td>"
        for v, sel, on in cases) + "</tr>" for tete, aide, cases in lignes)
    return (f'<table class="bib-cas" aria-label="{C.esc(titre)}"><thead><tr><td>{coin}</td>{"".join(th(*c) for c in colonnes)}</tr></thead>'
            f"<tbody>{corps}</tbody></table>")


# ================================================================================================ 1 · bétons
CLASSES_BETON = [f"C{a}/{b}" for a, b in EC.CLASSES_3_1]
GAMMAS_C = ((1.5, "1,5 · durable"), (1.2, "1,2 · accidentelle"))
ALPHAS_CC = ((1.0, "1,0 · recommandé"), (0.85, "0,85 · usage"))
AIDE_ALPHA_CC = "f_cd = α_cc · f_ck / γ_c (§3.1.6(1)P) ; l'annexe belge est à confirmer par le bureau"
COLONNES_EC2 = (
    ("fck", "f_ck", "résistance caractéristique sur cylindre", "MPa", 0),
    ("fck_cube", "f_ck,cube", "résistance caractéristique sur cube", "MPa", 0),
    ("fcm", "f_cm", "résistance moyenne en compression", "MPa", 0),
    ("fctm", "f_ctm", "résistance moyenne en traction", "MPa", 1),
    ("fctk_005", "f_ctk,0,05", "traction caractéristique, fractile 5 %", "MPa", 1),
    ("fctk_095", "f_ctk,0,95", "traction caractéristique, fractile 95 %", "MPa", 1),
    ("Ecm", "E_cm", "module d'élasticité sécant", "GPa", 0),
    ("eps_c2", "ε_c2", "déformation au pic, parabole-rectangle", "‰", 1),
    ("eps_cu2", "ε_cu2", "déformation ultime, parabole-rectangle", "‰", 1),
    ("n", "n", "exposant du diagramme parabole-rectangle", "", 2),
    ("fcd", "f_cd", "résistance de calcul en compression", "MPa", 1),
)
COLONNES_BUREAU = tuple(c for c in K.COLONNES_CLASSES if c[5] == "bureau")
# les colonnes de chaque lecture : (clé, symbole, nom, unité, décimales) — la vue « Méthode du bureau » reprend f_ck et
# f_ck,cube (la classe) puis les valeurs de la méthode historique
COLONNES_VUE = {"ec2": COLONNES_EC2,
                "bureau": tuple(c for c in COLONNES_EC2 if c[0] in ("fck", "fck_cube")) + tuple(c[:5] for c in COLONNES_BUREAU)}
GRANDEUR_DEFAUT = {"ec2": "fcd", "bureau": COLONNES_BUREAU[0][0]}      # f_cd ; α_b, la première valeur du bureau
GROUPES_BETON = (("ec2", "EN 1992-1-1"), ("bureau", "Méthode du bureau · ELS"))
# la BASE de chaque valeur (demande du 01/12/2026 : « dans la fiche, nomme chaque valeur et indique sa base, tabulée,
# calculée ou historique ») — tabulée : la classe de résistance la donne (tableau 3.1) ; calculée : une relation du
# tableau 3.1 ou une équation de l'EN ; historique : la méthode du bureau (contraintes admissibles, à l'ELS)
BASES_BETON = {"fck": "tabulée", "fck_cube": "tabulée", "fcm": "calculée", "fctm": "calculée", "fctk_005": "calculée",
               "fctk_095": "calculée", "Ecm": "calculée", "eps_c2": "calculée", "eps_cu2": "calculée", "n": "calculée",
               "fcd": "calculée", "fctd": "calculée", **{c[0]: "historique" for c in COLONNES_BUREAU}}


def _ligne_beton(fck: float, cube: int, alpha_cc: float, gamma_c: float) -> Dict:
    return {"nom": f"C{int(fck)}/{cube}", "fck": fck, "fck_cube": float(cube), "fcm": EC.fcm(fck), "fctm": EC.fctm(fck),
            "fctk_005": EC.fctk_005(fck), "fctk_095": EC.fctk_095(fck), "Ecm": EC.Ecm(fck), "eps_c2": EC.eps_c2(fck),
            "eps_cu2": EC.eps_cu2(fck), "n": EC.n_parabole(fck), "fcd": EC.fcd(fck, alpha_cc, gamma_c),
            "fctd": EC.fctk_005(fck) / gamma_c}


def _grandeur_vue(L: Lecture, cle: str, vues: Dict, vue: str, defauts: Dict) -> str:
    """La colonne choisie dans une vue (le clic dans le tableau la règle avec la ligne). Celle d'une AUTRE vue de la même
    rubrique — on vient de changer de vue — reprend en silence le défaut de celle-ci ; une inconnue aussi, et le dit."""
    v = L.brut.get(cle)
    cles = [c[0] for c in vues[vue]]
    if v in cles:
        L.out[cle] = v
        return v
    if v not in (None, "") and not any(v in [c[0] for c in cs] for cs in vues.values()):
        L._dit(cle, f"ignoré : {RF.repete(v, 40)} n'est pas proposé")
    L.out[cle] = defauts[vue]
    return defauts[vue]


def _termes_beton(x: Dict, b: Optional[Dict], alpha_cc: float, gamma_c: float) -> List[Dict]:
    """Les lignes de la fiche d'une classe : chaque valeur nommée, sa base (tabulée, calculée, historique) en tête de sa
    règle — la fiche figée de la note la garde ainsi."""
    def t(cle, symbole, nom, unite, regle, valeur=None):
        return {"symbole": symbole, "nom": nom, "valeur": x[cle] if valeur is None else valeur, "unite": unite,
                "regle": f"{BASES_BETON[cle]} · {regle}"}
    out = [
        t("fck", "f_ck", "résistance caractéristique sur cylindre à 28 jours", "MPa", "classe de résistance — tableau 3.1"),
        t("fck_cube", "f_ck,cube", "résistance caractéristique sur cube", "MPa", "classe de résistance — tableau 3.1"),
        t("fcm", "f_cm", "résistance moyenne", "MPa", "f_ck + 8 — tableau 3.1"),
        t("fctm", "f_ctm", "traction moyenne", "MPa", "0,30 · f_ck^(2/3) jusqu'à C50/60 ; 2,12 · ln(1 + f_cm/10) au-delà — tableau 3.1"),
        t("fctk_005", "f_ctk,0,05", "traction caractéristique, fractile 5 %", "MPa", "0,7 · f_ctm — tableau 3.1"),
        t("fctk_095", "f_ctk,0,95", "traction caractéristique, fractile 95 %", "MPa", "1,3 · f_ctm — tableau 3.1"),
        t("Ecm", "E_cm", "module d'élasticité sécant", "GPa", "22 · (f_cm/10)^0,3 — tableau 3.1"),
        t("eps_c2", "ε_c2", "déformation au pic, parabole-rectangle", "‰", "2,0 jusqu'à C50/60 ; 2,0 + 0,085 · (f_ck − 50)^0,53 au-delà — tableau 3.1"),
        t("eps_cu2", "ε_cu2", "déformation ultime, parabole-rectangle", "‰", "3,5 jusqu'à C50/60 ; 2,6 + 35 · ((90 − f_ck)/100)^4 au-delà — tableau 3.1"),
        t("n", "n", "exposant du diagramme parabole-rectangle", "", "2,0 jusqu'à C50/60 ; 1,4 + 23,4 · ((90 − f_ck)/100)^4 au-delà — tableau 3.1"),
        t("fcd", "f_cd", "RÉSISTANCE DE CALCUL EN COMPRESSION", "MPa",
          f"α_cc · f_ck / γ_c = {C.saisie(alpha_cc, 1, 2)} · {C.fr(x['fck'], 0)} / {C.nb(gamma_c, 2)} — §3.1.6(1)P, éq. (3.15)"),
        t("fctd", "f_ctd", "traction de calcul", "MPa", f"α_ct · f_ctk,0,05 / γ_c = 1,0 · f_ctk,0,05 / {C.nb(gamma_c, 2)} — §3.1.6(2)P, éq. (3.16)"),
    ]
    if b:
        for k, s, n, u, _, _ in COLONNES_BUREAU:
            src = " (depuis f_ck,cube, comme le calcul des poutres)" if k.startswith("tau") else ""
            out.append({"symbole": s, "nom": n, "valeur": b[k], "unite": u, "regle": f"{BASES_BETON[k]} · méthode du bureau, ELS{src}"})
    return out


def _r_betons(params: Dict, hote: str) -> Dict:
    """La rubrique « Bétons » : la CLASSE et la VALEUR se choisissent dans le tableau (une case règle les deux ; la
    ligne, la colonne et leur intersection s'allument) — plus de menu des classes dans la barre (refonte du 01/12/2026).
    La barre ne garde que la lecture (EN 1992-1-1 ou méthode historique du bureau, à l'ELS) ; les quatre f_cd de la classe —
    α_cc et γ_c — sont dans sa fiche (31/12/2026). Chaque valeur est nommée avec sa base (tabulée, calculée, historique)."""
    L = Lecture(params)
    classe = L.choix("classe", CLASSES_BETON, "C30/37")
    groupe = L.choix("groupe", ("ec2", "bureau"), "ec2")
    alpha_cc = L.choix("alpha_cc", tuple(a for a, _ in ALPHAS_CC), 1.0)
    gamma_c = L.choix("gamma_c", tuple(g for g, _ in GAMMAS_C), 1.5)
    grandeur = _grandeur_vue(L, "grandeur", COLONNES_VUE, groupe, GRANDEUR_DEFAUT)
    p = L.out
    lignes = [_ligne_beton(float(a), b, alpha_cc, gamma_c) for a, b in EC.CLASSES_3_1]
    bureau = {x["nom"]: x for x in K.classes()}
    x = next(li for li in lignes if li["nom"] == classe)
    b = bureau.get(classe)
    ec2 = groupe == "ec2"
    coefs = f"α<sub>cc</sub> = {C.saisie(alpha_cc, 1, 2)} · γ<sub>c</sub> = {C.nb(gamma_c, 2)}"
    barre = _barre(_onglets("groupe", groupe, GROUPES_BETON) + (_lu(f"f<sub>cd</sub> : {coefs}") if ec2 else ""))
    colonnes = COLONNES_VUE[groupe]
    def val(li, k):
        """La valeur d'une case : celle de la classe (EN 1992-1-1, ou f_ck et f_ck,cube), celle du bureau, ou rien."""
        if ec2 or k in ("fck", "fck_cube"):
            return li[k]
        bb = bureau.get(li["nom"])
        return bb[k] if bb else None
    th = '<tr><th class="nm">Classe</th>' + "".join(_th(s, u, f"{n} · {BASES_BETON[k]}") for k, s, n, u, _ in colonnes) + "</tr>"
    corps, extrait_lignes = "", []
    k_sel, s_sel, n_sel, u_sel, nd_sel = next(c for c in colonnes if c[0] == grandeur)
    v_sel = val(x, grandeur)
    texte = C.fr(v_sel, nd_sel) if v_sel is not None else "—"
    for li in lignes:
        on = li["nom"] == classe
        cases, ext = "", [li["nom"]]
        for k, s, n, u, nd in colonnes:
            v = val(li, k)
            sel = {"classe": li["nom"], "grandeur": k}
            cur = "cur" if (on and k == grandeur) else ""
            if v is None:
                cases += _td("—", sel, " ".join(c for c in ("vide", cur) if c), "classe hors des tableaux du bureau")
                ext.append("—")
            else:
                cases += _td(C.fr(v, nd), sel, cur, f"{li['nom']} · {n}")
                ext.append(C.fr(v, nd))
        corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}><th class="nm">{li["nom"]}</th>{cases}</tr>'
        if on:
            corps += _detail(len(colonnes) + 1, f"{li['nom']} · {C.symb_math(s_sel)} = <b>{texte}</b>{(NBSP + C.esc(u_sel)) if u_sel else ''} {_base(BASES_BETON[grandeur])}")
        extrait_lignes.append(ext)
    tableau = _tableau(th, corps, "bib-betons", axes="lc")
    entetes = ["Classe"] + [s for _, s, _, _, _ in colonnes]
    case = (CLASSES_BETON.index(classe), 1 + [c[0] for c in colonnes].index(grandeur))
    # (la source n'est pas répétée dans l'extrait : la liste des sources l'imprime une fois — le motif de l'audit
    #  PBA-06, relevé « non corrigé » pour cette rubrique, l'est le 01/12/2026)
    extrait = _extrait(entetes, extrait_lignes, case, "EN 1992-1-1, tableau 3.1 (calculé)" if ec2 else "Méthode du bureau (valeurs historiques, ELS)", "")
    termes = _termes_beton(x, b, alpha_cc, gamma_c)
    sources = [EC.SOURCE_BETON, EC.SOURCE_FCD]
    if b:
        sources.append(K.SOURCE_BUREAU)
    base = BASES_BETON[grandeur]
    if ec2:
        phrase = f"{classe} · {coefs}"
        cas = _cas(f"f_cd du {classe}, tous les cas", "f<sub>cd</sub> <small>MPa</small>",
                   [(f"α<sub>cc</sub> = {t}", AIDE_ALPHA_CC) for _, t in ALPHAS_CC],
                   [(f"γ<sub>c</sub> = {t}", "tableau 2.1N", [(C.fr(EC.fcd(x["fck"], a, g), 1), {"alpha_cc": a, "gamma_c": g, "grandeur": "fcd"},
                                                               a == alpha_cc and g == gamma_c) for a, _ in ALPHAS_CC]) for g, t in GAMMAS_C])
        cles = [("f_ctd", C.fr(x["fctd"], 2), "MPa", "f<sub>ctk,0,05</sub> / γ<sub>c</sub>")]
    else:
        phrase = f"{classe} · méthode historique du bureau, présentée à l'ELS (contraintes admissibles)"
        cas, cles = "", [("f_ck,cube", C.fr(x["fck_cube"], 0), "MPa", "tabulée · base des τ<sub>adm</sub>")] if grandeur != "fck_cube" else []
    avert = ["Classe hors des tableaux du bureau (α_b, μ, τ_adm : C20/25 à C40/50)."] if not ec2 and not b else []
    bande = _bande(texte, u_sel, s_sel, n_sel, phrase, hote, avert)
    return {"titre": "Bétons", "barre": barre, "tableau": tableau,
            "bande": _bande_plus(bande, cas + _cles(cles), base=base),
            "pourquoi": _pourquoi(f"Béton {classe}", "EN 1992-1-1, tableau 3.1 et §3.1.6 · base de chaque valeur : tabulée, calculée ou historique (bureau)",
                                  termes, sources, avert),
            "sources": _sources(*sources),
            "fiche": _fiche(f"Béton {classe}", s_sel, v_sel, u_sel, p, termes, sources, extrait, avert, texte=texte, phrase=phrase),
            "params": p, "message": L.message()}


# ================================================================================================ 2 · aciers
GAMMAS_S = ((EC.GAMMA_S, f"{C.nb(EC.GAMMA_S, 2)} · EN 1992-1-1"), (K.GAMMA_S_BUREAU, f"{C.nb(K.GAMMA_S_BUREAU, 2)} · bureau"))
AIDE_GAMMA_S = "tableau 2.1N : 1,15 à l'ELU ; le bureau prend 1,5 dans ses calculs béton"
VUES_ACIERS = (("nuances", "Nuances"), ("treillis", "Treillis soudés"))
# les colonnes du tableau des nuances : (clé, symbole, nom, unité, base) — la clé est le paramètre « grandeur »
COLONNES_NUANCES = (
    ("fyk", "f_yk", "limite d'élasticité caractéristique", "MPa", "tabulée"),
    ("fyd", "f_yd", "limite d'élasticité de calcul", "MPa", "calculée"),
    ("Es", "E_s", "module d'élasticité", "GPa", "tabulée"),
    ("eps_yd", "ε_yd", "allongement à la limite élastique de calcul", "‰", "calculée"),
    ("k", "k", "rapport caractéristique f_t / f_y", "", "tabulée"),
    ("eps_uk", "ε_uk", "allongement caractéristique sous charge maximale", "%", "tabulée"),
    ("classe", "", "classe de ductilité", "", "tabulée"),
)
# les colonnes du tableau des treillis : (clé, symbole, nom, unité) — la clé est le paramètre « grandeur_t » (les deux
# tableaux gardent chacun sa colonne choisie quand on passe de l'un à l'autre)
COLONNES_TREILLIS = (
    ("phil", "Ø_l", "diamètre des fils porteurs", "mm"),
    ("phit", "Ø_t", "diamètre des fils de répartition", "mm"),
    ("el", "e_l", "pas des fils porteurs", "mm"),
    ("et", "e_t", "pas des fils de répartition", "mm"),
    ("asl", "A_s,l", "section des fils porteurs par mètre", "mm²/m"),
    ("ast", "A_s,t", "section des fils de répartition par mètre", "mm²/m"),
    ("masse", "masse", "masse surfacique du treillis", "kg/m²"),
)
SOURCE_TREILLIS = ("Treillis soudés courants du bureau (désignation Ø_l/Ø_t/e_l/e_t) — "
                   "A_s = π · Ø²/4 · 1 000 / e, par mètre de largeur, dans chaque sens")


def _nuance_valeurs(n: Dict, gamma_s: float) -> Dict:
    """Les valeurs d'une nuance telles que le tableau les écrit (texte) et telles que la fiche les garde (valeur)."""
    fy = n["fyk"] / gamma_s
    k_html = f"≥ {C.nb(n['k_min'], 2)}" + (f" ; &lt; {C.nb(n['k_max'], 2)}" if n["k_max"] else "")
    return {"fyk": (C.fr(n["fyk"], 0), n["fyk"]), "fyd": (C.fr(fy, 1), fy), "Es": (C.fr(SA.E_S, 0), SA.E_S),
            "eps_yd": (C.fr(EC.eps_yd(fy), 2), EC.eps_yd(fy)),
            "k": (k_html, f"≥ {C.nb(n['k_min'], 2)}" + (f" et < {C.nb(n['k_max'], 2)}" if n["k_max"] else "")),
            "eps_uk": ("≥ " + C.fr(n["eps_uk_min"], 1), f"≥ {C.fr(n['eps_uk_min'], 1)}"),
            "classe": (C.esc(n["classe"] + " · " + n["usage"]), n["classe"])}


def _treillis_valeurs(t) -> Dict:
    from beton import treillis as TR
    asl, ast = TR.as_barres_mm2_m(t[0], t[2]), TR.as_barres_mm2_m(t[1], t[3])
    masse = (asl + ast) * 1e-6 * SA.MASSE_VOLUMIQUE
    return {"phil": (str(t[0]), t[0]), "phit": (str(t[1]), t[1]), "el": (str(t[2]), t[2]), "et": (str(t[3]), t[3]),
            "asl": (C.fr(asl, 0), asl), "ast": (C.fr(ast, 0), ast), "masse": (C.fr(masse, 2), masse)}


def _r_aciers(params: Dict, hote: str) -> Dict:
    """La rubrique « Aciers d'armature », deux tableaux : « Nuances » (la nuance ET la valeur se choisissent dans le
    tableau) et « Treillis soudés » (le treillis et sa colonne aussi). Refonte du 01/12/2026 : plus de menus « Nuance »
    ni « Treillis » dans la barre ; γ_s (il change f_yd et ε_yd) est dans la fiche d'une nuance (31/12/2026) — les treillis
    n'en dépendent pas. Les paramètres d'une vue restent dans l'adresse quand on montre l'autre."""
    from beton import treillis as TR
    L = Lecture(params)
    noms = [n["nom"] for n in SA.nuances()]
    nuance = L.choix("nuance", noms, "B500B")
    gamma_s = L.choix("gamma_s", tuple(g for g, _ in GAMMAS_S), EC.GAMMA_S)
    vue = L.choix("vue", tuple(k for k, _ in VUES_ACIERS), "nuances")
    treillis = L.choix("treillis", [TR.designation(t) for t in TR.TREILLIS_STANDARDS], TR.TREILLIS_DEFAUT)
    grandeur = L.choix("grandeur", tuple(c[0] for c in COLONNES_NUANCES), "fyd")
    grandeur_t = L.choix("grandeur_t", tuple(c[0] for c in COLONNES_TREILLIS), "asl")
    p = L.out
    f = SA.fiche(int(nuance[1:4]), nuance[4])
    fyd = f["fyk"] / gamma_s
    eps_yd = EC.eps_yd(fyd)
    barre = _barre(_onglets("vue", vue, VUES_ACIERS)
                   + (_lu(f"f<sub>yd</sub> et ε<sub>yd</sub> : γ<sub>s</sub> = {C.nb(gamma_s, 2)}") if vue == "nuances" else ""))
    if vue == "nuances":
        th = ('<tr><th class="nm">Nuance</th>' + _th("f_yk", "MPa", "limite d'élasticité caractéristique") + _th("f_yd", "MPa", f"f_yk / γ_s, γ_s = {C.nb(gamma_s, 2)}")
              + _th("E_s", "GPa", "module d'élasticité") + _th("ε_yd", "‰", "allongement à f_yd") + _th("k", "", "rapport caractéristique f_t / f_y, minimum (classe C : minimum et maximum)")
              + _th("ε_uk", "%", "allongement caractéristique sous charge maximale, minimum") + '<th class="tx">Classe de ductilité · usage</th></tr>')
        corps = ""
        for n in SA.nuances():
            on = n["nom"] == nuance
            vals = _nuance_valeurs(n, gamma_s)
            cases = "".join(_td(vals[k][0], {"nuance": n["nom"], "grandeur": k}, " ".join(c for c in ("tx" if k == "classe" else "", "cur" if on and k == grandeur else "") if c),
                                f"{n['nom']} · {nom}") for k, _, nom, _, _ in COLONNES_NUANCES)
            corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}><th class="nm">{n["nom"]}</th>{cases}</tr>'
            if on:
                k_, s_, nom_, u_, base_ = next(c for c in COLONNES_NUANCES if c[0] == grandeur)
                corps += _detail(len(COLONNES_NUANCES) + 1, f"{n['nom']} · {(C.symb_math(s_) + ' = ') if s_ else nom_ + ' '}<b>{vals[grandeur][0]}</b>"
                                 f"{(NBSP + C.esc(u_)) if u_ else ''} {_base(base_)}")
        tableau = _tableau(th, corps, "bib-aciers", axes="lc")
        j = [c[0] for c in COLONNES_NUANCES].index(grandeur)
        extrait = _extrait(["Nuance", "f_yk", "f_yd", "E_s", "ε_yd", "k", "ε_uk", "classe"],
                           [[n["nom"], C.fr(n["fyk"], 0), C.fr(n["fyk"] / gamma_s, 1), C.fr(SA.E_S, 0), C.fr(EC.eps_yd(n["fyk"] / gamma_s), 2),
                             f"≥ {C.nb(n['k_min'], 2)}", f"≥ {C.fr(n['eps_uk_min'], 1)} %", n["classe"]] for n in SA.nuances()],
                           (noms.index(nuance), j + 1), f"Aciers d'armature (γ_s = {C.nb(gamma_s, 2)})", "")
        termes = [
            {"symbole": "f_yk", "nom": "limite d'élasticité caractéristique", "valeur": f["fyk"], "unite": "MPa", "regle": f"tabulée · nuance {nuance} — §3.2.2"},
            {"symbole": "γ_s", "nom": "coefficient partiel de l'acier", "valeur": gamma_s, "unite": "", "regle": "tableau 2.1N (1,15 à l'ELU) ; 1,5 : méthode du bureau"},
            {"symbole": "f_yd", "nom": "LIMITE D'ÉLASTICITÉ DE CALCUL", "valeur": fyd, "unite": "MPa", "regle": f"calculée · f_yk / γ_s = {C.fr(f['fyk'], 0)} / {C.nb(gamma_s, 2)} — §3.2.7(2)"},
            {"symbole": "E_s", "nom": "module d'élasticité", "valeur": SA.E_S, "unite": "GPa", "regle": "tabulée · valeur de calcul — §3.2.7(4)"},
            {"symbole": "ε_yd", "nom": "allongement à la limite élastique de calcul", "valeur": eps_yd, "unite": "‰", "regle": "calculée · f_yd / E_s"},
            {"symbole": "k", "nom": "rapport caractéristique f_t / f_y", "valeur": f"≥ {C.nb(f['k_min'], 2)}" + (f" et < {C.nb(f['k_max'], 2)}" if f["k_max"] else ""), "unite": "",
             "regle": f"tabulée · classe {f['classe']} — annexe C, tableau C.1"},
            {"symbole": "ε_uk", "nom": "allongement caractéristique sous charge maximale", "valeur": f"≥ {C.fr(f['eps_uk_min'], 1)}", "unite": "%",
             "regle": f"tabulée · classe {f['classe']} — annexe C, tableau C.1"},
            {"symbole": "", "nom": "classe de ductilité", "valeur": f["classe"], "unite": "", "regle": f"tabulée · {f['usage']} — annexe C, tableau C.1"},
            {"symbole": "ρ", "nom": "masse volumique", "valeur": SA.MASSE_VOLUMIQUE, "unite": "kg/m³", "regle": "§3.2.7(3)"},
        ]
        sources = [SA.SOURCE, EC.SOURCE_GAMMA_S]
        k_, sym, nom, unite, base = next(c for c in COLONNES_NUANCES if c[0] == grandeur)
        n_sel = next(n for n in SA.nuances() if n["nom"] == nuance)
        valeur, v_fiche = _nuance_valeurs(n_sel, gamma_s)[grandeur]
        phrase = f"{nuance} · γ<sub>s</sub> = {C.nb(gamma_s, 2)}" + ("" if gamma_s == EC.GAMMA_S else " (méthode du bureau)")
        par_gamma = {g: _nuance_valeurs(n_sel, g) for g, _ in GAMMAS_S}
        cas = _cas(f"f_yd et ε_yd du {nuance}, tous les cas", "", [(f"γ<sub>s</sub> = {t}", AIDE_GAMMA_S) for _, t in GAMMAS_S],
                   [(f"{C.symb_math(s_)} <small>{u_}</small>", nom_, [(par_gamma[g][k][0], {"gamma_s": g, "grandeur": k}, g == gamma_s and k == grandeur)
                                                                      for g, _ in GAMMAS_S]) for k, s_, nom_, u_, _ in COLONNES_NUANCES if k in ("fyd", "eps_yd")])
        cles = [("", C.esc(f["classe"]), "", "classe de ductilité")]
        titre, sous = f"Acier {nuance}", "EN 1992-1-1 §3.2 et annexe C"
    else:
        th = ('<tr><th class="nm">Treillis</th>' + _th("Ø_l", "mm", "fils porteurs") + _th("Ø_t", "mm", "fils de répartition") + _th("e_l", "mm", "maille des fils porteurs")
              + _th("e_t", "mm", "maille des fils de répartition") + _th("A_s,l", "mm²/m", "section des fils porteurs par mètre") + _th("A_s,t", "mm²/m", "section des fils de répartition par mètre")
              + _th("masse", "kg/m²", f"ρ = {C.fr(SA.MASSE_VOLUMIQUE, 0)} kg/m³") + "</tr>")
        corps = ""
        for t in TR.TREILLIS_STANDARDS:
            des = TR.designation(t)
            on = des == treillis
            vals = _treillis_valeurs(t)
            cases = "".join(_td(vals[k][0], {"treillis": des, "grandeur_t": k}, "cur" if on and k == grandeur_t else "", f"{des} · {nom}")
                            for k, _, nom, _ in COLONNES_TREILLIS)
            corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}><th class="nm">{des}</th>{cases}</tr>'
            if on:
                corps += _detail(len(COLONNES_TREILLIS) + 1, f"{des} · A<sub>s</sub> = <b>{vals['asl'][0]}</b> / <b>{vals['ast'][0]}</b>{NBSP}mm²/m "
                                 f"(porteurs / répartition) · {vals['masse'][0]}{NBSP}kg/m²")
        tableau = _tableau(th, corps, "bib-treillis", axes="lc")
        t = TR.parse_designation(treillis)
        vals = _treillis_valeurs(t)
        j = [c[0] for c in COLONNES_TREILLIS].index(grandeur_t)
        extrait = _extrait(["Treillis", "Ø_l", "Ø_t", "e_l", "e_t", "A_s,l", "A_s,t", "masse"],
                           [[TR.designation(x)] + [_treillis_valeurs(x)[k][0] for k, *_ in COLONNES_TREILLIS] for x in TR.TREILLIS_STANDARDS],
                           ([TR.designation(x) for x in TR.TREILLIS_STANDARDS].index(treillis), j + 1),
                           "Treillis soudés courants — A_s par mètre (mm²/m), masse (kg/m²)", "")
        # la fiche d'un treillis ne reprend plus la nuance ni γ_s (ils ne changent ni sa section ni sa masse) : ses fils,
        # ses pas, sa section dans les deux sens, sa masse
        termes = [
            {"symbole": "Ø_l", "nom": "diamètre des fils porteurs", "valeur": t[0], "unite": "mm", "regle": f"désignation {treillis} (Ø_l/Ø_t/e_l/e_t)"},
            {"symbole": "Ø_t", "nom": "diamètre des fils de répartition", "valeur": t[1], "unite": "mm", "regle": f"désignation {treillis}"},
            {"symbole": "e_l", "nom": "pas des fils porteurs", "valeur": t[2], "unite": "mm", "regle": f"désignation {treillis}"},
            {"symbole": "e_t", "nom": "pas des fils de répartition", "valeur": t[3], "unite": "mm", "regle": f"désignation {treillis}"},
            {"symbole": "A_s,l", "nom": "SECTION DES FILS PORTEURS PAR MÈTRE", "valeur": vals["asl"][1], "unite": "mm²/m",
             "regle": f"calculée · π Ø_l²/4 · 1000 / e_l = π · {t[0]}²/4 · 1000 / {t[2]}"},
            {"symbole": "A_s,t", "nom": "section des fils de répartition par mètre", "valeur": vals["ast"][1], "unite": "mm²/m",
             "regle": f"calculée · π Ø_t²/4 · 1000 / e_t = π · {t[1]}²/4 · 1000 / {t[3]}"},
            {"symbole": "m", "nom": "masse surfacique", "valeur": vals["masse"][1], "unite": "kg/m²",
             "regle": f"calculée · (A_s,l + A_s,t) · ρ = ({vals['asl'][0]} + {vals['ast'][0]}) · 10⁻⁶ · {C.fr(SA.MASSE_VOLUMIQUE, 0)}"},
            {"symbole": "ρ", "nom": "masse volumique de l'acier", "valeur": SA.MASSE_VOLUMIQUE, "unite": "kg/m³", "regle": "§3.2.7(3)"},
        ]
        sources = [SOURCE_TREILLIS, SA.SOURCE]
        k_, sym, nom, unite = next(c for c in COLONNES_TREILLIS if c[0] == grandeur_t)
        valeur, v_fiche = vals[grandeur_t]
        base = "tabulée" if grandeur_t in ("phil", "phit", "el", "et") else "calculée"
        phrase = f"treillis {treillis} · Ø<sub>l</sub>/Ø<sub>t</sub>/e<sub>l</sub>/e<sub>t</sub> (mm)"
        cas, cles = "", [c for c in (("A_s,l", vals["asl"][0], "mm²/m", "porteurs") if grandeur_t != "asl" else None,
                            ("A_s,t", vals["ast"][0], "mm²/m", "répartition") if grandeur_t != "ast" else None,
                            ("Ø", f"{t[0]}/{t[1]}", "mm", "porteurs / répartition"), ("e", f"{t[2]}/{t[3]}", "mm", "pas"),
                            ("m", vals["masse"][0], "kg/m²", "masse") if grandeur_t != "masse" else None) if c]
        titre, sous = f"Treillis soudé {treillis}", "section par mètre dans les deux sens, masse"
    bande = _bande(valeur, unite, sym, nom, phrase, hote)
    return {"titre": "Aciers d'armature", "barre": barre, "tableau": tableau,
            "bande": _bande_plus(bande, cas + _cles(cles), base=base),
            "pourquoi": _pourquoi(titre, sous, termes, sources),
            "sources": _sources(*sources),
            "fiche": _fiche(titre, sym, v_fiche, unite, p, termes, sources, extrait, texte=_texte_brut(valeur), phrase=phrase),
            "params": p, "message": L.message()}


# ================================================================================================ 3 · sections
MODES = (("barres", "Barres"), ("nappe", "Par mètre"))
NOMS_FORMULES = {"a": "aire d'une barre", "As": "section", "m": "masse d'une barre", "M": "masse", "e": "espacement", "n": "barres par mètre",
                 "taux": "taux A_s,req / A_s"}


def _espacement(L: Lecture) -> Tuple[str, float]:
    """L'espacement d'une nappe : (clé de colonne ou « libre », e en cm). L'ANCIENNE convention de l'adresse est lue
    d'abord — une clé de colonne du tableau (« e15 », « n4 ») — puis la nouvelle : un nombre de centimètres, la saisie
    hors matrice (0 < e ≤ 100, que le moteur gère : ``espacement = libre``). Un nombre ÉGAL à l'espacement d'une colonne
    EST cette colonne (sa clé dans l'adresse ; l'égalité est celle du moteur, au bit près : 16,7 n'est pas 100/6 — audit
    PBA-05) ; un texte illisible reprend « e15 » et le message le dit."""
    cols = {x["cle"]: x["e"] for x in AM.ESPACEMENTS}
    v = L.brut.get("espacement")
    if v is None or (isinstance(v, str) and not v.strip()):
        v = "e15"
    if isinstance(v, str) and v in cols:
        L.out["espacement"] = v
        return v, cols[v]
    try:
        if isinstance(v, bool) or "_" in str(v):
            raise ValueError
        e = float(str(v).replace(",", ".").replace(NBSP, "").replace(" ", ""))
        if not math.isfinite(e):
            raise ValueError
    except (ValueError, TypeError):
        L._dit("espacement", f"ignoré : {RF.repete(v, 40)} n'est ni une colonne du tableau ni un espacement en cm")
        L.out["espacement"] = "e15"
        return "e15", cols["e15"]
    if not 0 < e <= AM.E_LIBRE_MAX:
        L._dit("espacement", f"ignoré : {C.nb(e, 2)} cm sort de 0 (exclu) à {C.nb(AM.E_LIBRE_MAX)} cm")
        L.out["espacement"] = "e15"
        return "e15", cols["e15"]
    col = next((k for k, x in cols.items() if x == e), None)
    if col:
        L.out["espacement"] = col
        return col, e
    L.out["espacement"] = int(e) if e.is_integer() else e
    return AM.LIBRE, e


def _r_sections(params: Dict, hote: str) -> Dict:
    """La rubrique « Sections » : le tableau du bureau Ø × nombre de barres (ou Ø × espacement, par mètre). Refonte du
    01/12/2026 : le Ø se choisit par sa ligne (l'en-tête de la ligne garde le nombre ou l'espacement saisis), le nombre
    ou l'espacement par la case ; la barre ne garde que la lecture (barres, par mètre) et A_s requis. Ce que le tableau du
    bureau ne propose pas mais que le moteur calcule (jusqu'à 200 barres, un espacement libre) se tape dans sa DERNIÈRE
    colonne, qui donne alors la section de chaque Ø (31/12/2026 : ce champ était au-dessus du tableau)."""
    L = Lecture(params)
    mode = L.choix("mode", tuple(k for k, _ in MODES), "barres")
    d = L.choix("d", AT.DIAMETRES, 12)
    n = L.nombre("n", 4, 1, AM.N_MAX_SAISIE, entier=True)
    esp, e_cm = _espacement(L)
    as_req = L.nombre("As_req", None, 0, AM.AS_REQ_MAX, vide=0.0)
    p = L.out
    besoin = {"mode": mode, "d": d, "n": int(n), "espacement": esp, "e_libre": e_cm, "As_req": float(as_req or 0.0)}
    r = AM.calculer(besoin)
    ret, opt, tab = r["disposition"], r.get("optimale"), r["tableau"]
    unite = AM.UNITES[mode]
    # la dernière colonne du tableau, libre : un nombre de barres ou un espacement que le tableau du bureau n'a pas
    libre = int(n) not in AT.NOMBRES if mode == "barres" else esp == AM.LIBRE
    if mode == "barres":
        saisie = _num("n", int(n) if libre else None, "", "n")
        aide = f"un autre nombre de barres, jusqu'à {AM.N_MAX_SAISIE} : même formule"
    else:
        saisie = _num("espacement", e_cm if libre else None, "cm", "e")
        aide = f"un autre espacement (0 < e ≤ {C.nb(AM.E_LIBRE_MAX)} cm) : même formule"
    th_libre = f'<th class="k lib" rowspan="2" title="{C.esc(aide)}"><b>autre</b>{saisie}</th>'
    barre = _barre(_onglets("mode", mode, MODES)
                   + _champ("As_req", "A<sub>s</sub> requis", _num("As_req", as_req if as_req else None, unite, "facultatif"),
                            "la plus petite section du tableau qui suffit est marquée d'une étoile")
                   + _lu(f"A<sub>s</sub> en {unite}"))
    # le tableau de l'image du bureau : Ø × (n barres | n barres par mètre et espacements fixes)
    th1 = ('<tr class="r1"><th class="nm" rowspan="2">Ø<span class="u">mm</span></th><th rowspan="2" class="m" title="aire d\'une barre">A<span class="u">mm²</span></th>'
           f'<th rowspan="2" class="m" title="masse linéique, ρ = {C.fr(tab["masse_volumique"], 0)} kg/m³">kg/m</th>'
           + (f'<th colspan="{len(AT.NOMBRES)}">Nombre de barres</th>' if mode == "barres"
              else f'<th colspan="{len(AT.NOMBRES)}">Barres par mètre · espacement (cm)</th><th colspan="{len(AT.ESPACEMENTS_FIXES)}">Espacement fixe (cm)</th>')
           + th_libre + "</tr>")
    th2 = "<tr class=\"r2\">" + "".join(f'<th class="k"><b>{k}</b>' + (f'<small>{tab["espacements_n_txt"][k - 1]}</small>' if mode == "nappe" else "") + "</th>" for k in AT.NOMBRES)
    if mode == "nappe":
        th2 += "".join(f'<th class="k"><b>{e}</b></th>' for e in AT.ESPACEMENTS_FIXES)
    th2 += "</tr>"
    corps = ""
    n_cols = 4 + sum(1 for ca in tab["lignes"][0]["cases"] if ca["utile"])
    masse_u = ret["unite_masse"]
    lignes_ex, case_ex, cols_ex = [], None, []
    for i, li in enumerate(tab["lignes"]):
        on = li["d"] == d
        cases, ext = "", [str(li["d"]), C.fr(li["aire"], 1), li["masse_txt"]]
        for ca in li["cases"]:
            if not ca["utile"]:
                continue
            col = ca["colonne"]
            if i == 0:
                cols_ex.append(col[1:] if mode == "barres" or col.startswith("e") else next(x["libelle"] for x in AM.ESPACEMENTS if x["cle"] == col))
            sel = {"d": li["d"], **({"n": int(col[1:])} if mode == "barres" else {"espacement": col})}
            cls = " ".join(k for k, v in (("cur", ca["retenue"]), ("opt", ca["optimale"]), ("ok", ca["suffit"] and not ca["retenue"] and not ca["optimale"])) if v)
            txt = C.fr(ca["arrondi"], 0) + ('<i class="mk">★</i>' if ca["optimale"] else "")
            cases += _td(txt, sel, cls)
            ext.append(C.fr(ca["arrondi"], 0))
            if ca["retenue"]:
                case_ex = (i, len(ext) - 1)
        if libre:
            As = AT.section(int(n), li["d"]) if mode == "barres" else AT.section_par_metre(li["d"], e_cm)
            cases += _td(C.fr(AT.arrondi(As), 0), {"d": li["d"], **({"n": int(n)} if mode == "barres" else {"espacement": p["espacement"]})}, "cur" if on else "")
        else:
            cases += '<td class="lib"></td>'
        # l'en-tête de la ligne règle le Ø SEUL : le nombre de barres ou l'espacement saisis hors du tableau restent
        corps += (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}>{_th_sel(str(li["d"]), {"d": li["d"]}, f"Ø {li['d']} (garde le nombre ou l’espacement)")}'
                  f'<td class="m">{C.fr(li["aire"], 1)}</td><td class="m">{C.esc(li["masse_txt"])}</td>{cases}</tr>')
        if on:
            corps += _detail(n_cols, f"{C.esc(ret['nom'])} · A<sub>s</sub> = <b>{C.fr(ret['As'], 0)}</b>{NBSP}{unite} · "
                                     f"{C.fr(ret['masse'], 2)}{NBSP}{masse_u}")
        lignes_ex.append(ext)
    tableau = _tableau(th1 + th2, corps, "bib-sections", axes="lc")
    avert = [a["message"] for a in r["avertissements"]]
    termes = [{"symbole": t["symbole"], "nom": NOMS_FORMULES.get(t["cle"], t["cle"]), "valeur": t["resultat"], "unite": t["unite"],
               "regle": t["expression"] + " ; " + " ; ".join(f"{x['symbole']} = {C.nb(x['valeur'], 2)} {x['unite']}".rstrip() for x in t["termes"])} for t in ret["formules"]]
    termes.insert(0, {"symbole": "A_s", "nom": "SECTION DE LA DISPOSITION RETENUE", "valeur": ret["As"], "unite": unite, "regle": ret["nom"]})
    if opt:
        termes.append({"symbole": "A_s,opt", "nom": "la plus économique qui suffit", "valeur": opt["As"], "unite": unite, "regle": f"{opt['nom']} pour {C.fr(as_req, 0)} {unite} requis"})
    sources = [f"{AT.LEGENDE_IMAGE} — tableau du bureau recalculé (ρ = {C.fr(tab['masse_volumique'], 0)} kg/m³)"]
    phrase = C.esc(ret["nom"]) + (f" — la plus économique qui suffit pour {C.fr(as_req, 0)} {unite} : <b>{C.esc(opt['nom'])}</b> ★" if opt else "")
    # les données clés, avec leurs unités : l'aire d'une barre, la masse de la disposition, et pour une nappe les barres
    # par mètre et l'espacement ; le taux quand A_s requis est donné
    cles = [("a", C.fr(ret["aire"], 1), "mm²", "aire d'une barre"),
            ("M", C.fr(ret["masse"], 2), masse_u, "masse" + (" des barres" if mode == "barres" else " de la nappe"))]
    if mode == "nappe":
        cles += [("n", C.nb(ret["barres_par_metre"], 2), "barres/m", ""), ("e", AM.libelle_espacement(ret["e"]), "cm", "espacement")]
    if as_req:
        cles.append(("", C.fr(as_req / ret["As"] * 100.0, 0) + NBSP + "%", "", f"taux A<sub>s,req</sub> / A<sub>s</sub> — {'suffit' if ret['suffit'] else 'ne suffit pas'}"))
    entetes = ["Ø", "A (mm²)", "kg/m"] + [("n = " if mode == "barres" else "e = ") + c for c in cols_ex]
    extrait = _extrait(entetes, lignes_ex, case_ex, f"Sections d'armatures — {'barres (mm²)' if mode == 'barres' else 'nappe par mètre (mm²/m)'}, tableau du bureau", "")
    bande = _bande(C.fr(ret["As"], 0), unite, "A_s", "section de la disposition retenue", phrase, hote, avert)
    return {"titre": "Sections et masses", "barre": barre, "tableau": tableau,
            "bande": _bande_plus(bande, _cles(cles)),
            "pourquoi": _pourquoi(C.esc(ret["nom"]), "Tableau des sections d'armatures du bureau", termes, sources, avert),
            "sources": _sources(*sources),
            "fiche": _fiche(f"Armatures {ret['nom']}", "A_s", ret["As"], unite, p, termes, sources, extrait, avert, texte=C.fr(ret["As"], 0), phrase=phrase),
            "params": p, "message": L.message()}


# ================================================================================================ 4 · enrobages
def _r_enrobages(params: Dict, hote: str) -> Dict:
    """La rubrique « Enrobages » et ses deux onglets (« Calcul », « Tableaux ») : api_web/biblio_enrobages.py (importé
    ici, à l'appel : il prend ses briques dans ce fichier)."""
    from api_web import biblio_enrobages
    return biblio_enrobages.rendre(params, hote)


# ================================================================================================ 5 · ancrages
GRANDEURS = (("lbd", "l_bd · ancrage"), ("l0", "l_0 · recouvrement"))
RHO1 = ((20.0, "< 25 %"), (33.0, "33 %"), (50.0, "50 %"), (100.0, "> 50 %"))


def _r_ancrages(params: Dict, hote: str) -> Dict:
    """La rubrique « Ancrages et recouvrements » : le tableau Ø × classe de la longueur choisie (l_bd ou l_0). Le Ø et la classe
    se choisissent par la case ; sa fiche donne d'un coup l_bd et les quatre l_0 (selon la part de barres recouvertes), pour les
    deux conditions d'adhérence (31/12/2026 : ces choix étaient au-dessus du tableau). Ce qui sort du cas courant — acier B400,
    barre comprimée, crochet, c_d, contrainte, pression, barre soudée — est dans « Options »."""
    L = Lecture(params)
    grandeur = L.choix("grandeur", tuple(k for k, _ in GRANDEURS), "lbd")
    phi = L.choix("phi", AN.DIAMETRES, 16)
    classe = L.choix("classe", AN.CLASSES, "C30/37")
    fyk = L.choix("fyk", AN.NUANCES, 500)
    cond = L.choix("conditions", tuple(k for k, _ in AN.CONDITIONS), "bonnes")
    soll = L.choix("sollicitation", tuple(k for k, _ in AN.SOLLICITATIONS), "traction")
    forme = L.choix("forme", tuple(k for k, _ in AN.FORMES), "droit")
    c_d = L.nombre("c_d", None, 0, 1000, vide=None)
    soude = L.case("soude", False)
    taux = L.nombre("taux", 1.0, 0.0, 1.0)
    rho1 = L.choix("rho1", tuple(r for r, _ in RHO1), 100.0)
    pres = L.nombre("p", 0.0, 0, 100)
    p = L.out
    res = AN.calculer({"phi": phi, "classe": classe, "fyk": fyk, "conditions": cond, "sollicitation": soll, "forme": forme, "c_d": c_d,
                       "soude": soude, "taux": taux, "rho1": rho1, "p": pres})
    t = AN.tableau(grandeur, cond, fyk, rho1)
    comprime = soll == "compression"
    sans_effet = " — sans effet en compression (α = 1, §8.4.4)" if comprime else ""
    options = (_champ("fyk", "Acier", _segments("fyk", fyk, [(n, f"B{n}") for n in AN.NUANCES]))
               + _champ("sollicitation", "Barre", _segments("sollicitation", soll, (("traction", "tendue"), ("compression", "comprimée"))))
               + _champ("forme", "Ancrage", _segments_grises("forme", forme, (("droit", "droit"), ("courbe", "crochet · coude")),
                                                             {"courbe": "en compression, la forme n'intervient pas : α1 = 1 (§8.4.4)"} if comprime else None),
                        "un crochet, un coude ou une boucle ne raccourcissent l'ancrage que si c_d > 3 Ø (α1 = 0,7, tableau 8.2)")
               + _champ("c_d", "c<sub>d</sub>", _num("c_d", c_d, "mm", "—"), "enrobage ou demi-entraxe des barres (figure 8.3) : α1 et α2" + sans_effet)
               + _champ("taux", "σ<sub>sd</sub> / f<sub>yd</sub>", _num("taux", taux), "la contrainte de la barre à l'origine de l'ancrage rapportée à f_yd (ou A_s,req / A_s,prov)")
               + _champ("p", "Pression p", _num("p", pres, "MPa"), "pression transversale le long de l'ancrage : α5 = 1 − 0,04 p" + sans_effet)
               + _champ("soude", "", _case("soude", soude, "Barre transversale soudée", "α4 = 0,7 (§8.6)")))
    regles = (fyk != 500) + comprime + (forme != "droit") + (c_d is not None) + (taux < 1.0) + (pres > 0.0) + bool(soude)
    adherence = "bonnes" if cond == "bonnes" else "autres"
    recouvre = f" · {C.esc(dict(RHO1)[rho1])} de barres recouvertes" if grandeur == "l0" else ""
    barre = _barre(_onglets("grandeur", grandeur, [(k, C.symb_math(v)) for k, v in GRANDEURS])
                   + _lu(f"{C.symb_math('l_bd' if grandeur == 'lbd' else 'l_0')} en mm · B{fyk} · {adherence} conditions{recouvre}")
                   + _options("options", "Options", options, regles, "acier B400, barre comprimée, crochet, c_d, σ_sd / f_yd, pression transversale, barre soudée"))
    # le tableau Ø × classe de la grandeur, la case [Ø ; classe] allumée ; la ligne des coefficients l/Ø
    th = ('<tr><th class="nm">Ø<span class="u">mm</span></th>' + "".join(f'<th class="{"on" if c == classe else ""}"><span class="s">{c}</span><span class="u">{C.fr(t["coefficients"][c], 1)} Ø</span></th>' for c in t["classes"]) + "</tr>")
    corps = ""
    val = res[grandeur]["valeur"]
    sym, nom = ("l_bd", "longueur d'ancrage de calcul") if grandeur == "lbd" else ("l_0", "longueur de recouvrement de calcul")
    for d in t["diametres"]:
        on = ' class="on"' if d == phi else ""
        cases = ""
        for c in t["classes"]:
            ce = t["cellules"][d][c]
            if d == phi and c == classe:
                # la case choisie dit ses DEUX longueurs : la retenue (arrondie au cm supérieur) et la calculée — celles de la
                # case du tableau ; la bande dit le cas courant (réductions comprises)
                cases += _td(f"{_mm(ce['cm'])}<small>{C.fr(ce['mm'], 0)} calc.</small>", {"phi": d, "classe": c}, "cur",
                             f"{C.fr(ce['mm'], 0)} mm calculés ({C.fr(ce['k'], 1)} Ø), {_mm(ce['cm'])} mm retenus (arrondi au cm supérieur)")
            else:
                cases += _td(_mm(ce["cm"]), {"phi": d, "classe": c}, "col" if c == classe else "", f"{C.fr(ce['mm'], 0)} mm calculés ({C.fr(ce['k'], 1)} Ø)")
        gros = ' <small title="gros diamètre (§8.8) : recouvrement sous conditions, tableau approximatif au-delà de Ø 32">gros Ø</small>' if d > AN.PHI_GRANDE else ""
        corps += f'<tr{on}><th class="nm">{d}{gros}</th>{cases}</tr>'
        if d == phi:
            corps += _detail(len(t["classes"]) + 1, f"Ø{NBSP}{phi} · {classe} · {C.symb_math(sym)} = <b>{_mm(AN.arrondi_cm(val))}</b>{NBSP}mm retenus "
                                                    f"({C.fr(val, 0)}{NBSP}mm calculés)")
    tableau = _tableau(th, corps, "bib-anc", axes="lc")
    case_mm = t["cellules"][phi][classe]["cm"]
    avert = [a["message"] for a in res["avertissements"]]
    reduit = abs(val - t["cellules"][phi][classe]["mm"]) > 1e-9
    phrase = (f"Ø {phi} · {classe} · B{fyk} · {adherence} conditions · barre {'tendue' if soll == 'traction' else 'comprimée'}, "
              f"{'droite' if forme == 'droit' else 'crochet ou coude'}" + (f" · σ<sub>sd</sub> = {C.nb(taux, 2)} f<sub>yd</sub>" if taux < 1 else "")
              + (f" · ρ<sub>1</sub> {dict(RHO1)[rho1]}" if grandeur == "l0" else "")
              + (f" — la case du tableau ({_mm(case_mm)} mm) vaut pour une barre droite tendue pleinement sollicitée, sans réduction" if reduit else " · arrondi au cm supérieur"))
    # (audit du 28/11/2026, PBA-06) la ligne de contrôle de la NIT 260 ne se cite que sous un tableau qu'elle contrôle :
    # B500, bonnes conditions et, pour l_0, α6 = 1,5 (plus de 50 % de barres recouvertes, son tableau 25) ; le titre de
    # l'extrait dit ρ1 et α6 (ses cases en dépendent) ; la source n'y est pas répétée (la liste des sources la porte)
    controle = fyk == 500 and cond == "bonnes" and (grandeur == "lbd" or rho1 == 100.0)
    sources = [AN.SOURCE] + (["Contrôle : " + AN.CONTROLE] if controle else [])
    recouvert = f", ρ_1 {dict(RHO1)[rho1]} (α_6 = {C.nb(AN.alpha6(rho1), 2)})" if grandeur == "l0" else ""
    extrait = _extrait(["Ø"] + list(t["classes"]), [[str(d)] + [_mm(t["cellules"][d][c]["cm"]) for c in t["classes"]] for d in t["diametres"]],
                       (t["diametres"].index(phi), t["classes"].index(classe) + 1),
                       f"{'l_bd' if grandeur == 'lbd' else 'l_0'} (mm) — B{fyk}, {adherence} conditions d'adhérence{recouvert}, "
                       "arrondi au cm supérieur", "")
    # la longueur calculée à côté de la retenue (la valeur en grand) ; le minimum (l_b,min ou l_0,min), qui gouverne parfois
    r_g = res[grandeur]
    cles = [(sym, C.fr(val, 0), "mm", "calculée"),
            ("l_b,min" if grandeur == "lbd" else "l_0,min", C.fr(r_g["min"], 0), "mm", "minimum" + (" — il gouverne" if r_g.get("gouverne_min") else ""))]
    # tous les cas de la barre, avec les options en cours : l_bd, puis l_0 selon la part de barres recouvertes (tableau 8.3)
    lignes_cas = []
    for k, _ in AN.CONDITIONS:
        par_rho = {r: AN.calculer({**res["entree"], "conditions": k, "rho1": r}) for r, _ in RHO1}
        long = [(_mm(AN.arrondi_cm(par_rho[rho1]["lbd"]["valeur"])), {"conditions": k, "grandeur": "lbd"}, k == cond and grandeur == "lbd")]
        long += [(_mm(AN.arrondi_cm(par_rho[r]["l0"]["valeur"])), {"conditions": k, "grandeur": "l0", "rho1": r}, k == cond and grandeur == "l0" and r == rho1)
                 for r, _ in RHO1]
        lignes_cas.append((f"{'bonnes' if k == 'bonnes' else 'autres'} conditions", dict(AN.CONDITIONS)[k], long))
    cas = _cas(f"Ø {phi}, {classe} : ancrage et recouvrements", "mm", [(f"{C.symb_math('l_bd')}<small>ancrage</small>", "longueur d'ancrage de calcul")]
               + [(f"{C.symb_math('l_0')}<small>{C.esc(t)}</small>", f"longueur de recouvrement, {t} de barres recouvertes dans la section (α6, tableau 8.3)") for _, t in RHO1],
               lignes_cas)
    bande = _bande(_mm(AN.arrondi_cm(val)), "mm", sym, nom, phrase, hote, avert)
    return {"titre": "Ancrages et recouvrements", "barre": barre, "tableau": tableau,
            "bande": _bande_plus(bande, cas + _cles(cles), base="retenue"),
            "pourquoi": _pourquoi(f"{C.symb_math(sym)} · Ø {phi} {classe} B{fyk}", "EN 1992-1-1 §8.4 et §8.7.3", res["termes"], sources, avert, nd=3),
            "sources": _sources(*sources),
            "fiche": _fiche(f"{'Ancrage' if grandeur == 'lbd' else 'Recouvrement'} Ø {phi} {classe} B{fyk}", sym, val, "mm", p, res["termes"], sources, extrait, avert,
                            texte=_mm(AN.arrondi_cm(val)), phrase=phrase, nd=3),
            "params": p, "message": L.message()}


# ================================================================================================ 6 · hourdis
def _r_hourdis(params: Dict, hote: str) -> Dict:
    """La rubrique « Hourdis » (catalogues des fabricants, vues « Profil » et « Gamme ») : api_web/biblio_hourdis.py
    (importé ici, à l'appel : il prend ses briques dans ce fichier)."""
    from api_web import biblio_hourdis
    return biblio_hourdis.rendre(params, hote)


# ================================================================================================ la porte
RENDUS = {"betons": _r_betons, "aciers": _r_aciers, "sections": _r_sections, "enrobages": _r_enrobages, "ancrages": _r_ancrages,
          "hourdis": _r_hourdis}


def consulter(rubrique: Optional[str], params: Optional[Dict], hote: str = "page") -> Dict:
    """La rubrique rendue pour ces paramètres (les absents prennent leur défaut, les illisibles aussi — ``message`` le
    dit) ; une rubrique inconnue ouvre la première. ``hote`` : « page » ou « note » (les boutons de la bande)."""
    if hote not in HOTES:
        raise ValueError(f"hôte inconnu : {hote!r} (page ou note)")
    r = rubrique if rubrique in RENDUS else RUBRIQUE_DEFAUT
    out = RENDUS[r](params, hote)
    out["rubrique"] = r
    out["bibliotheque"] = BIBLIOTHEQUE
    if rubrique is not None and rubrique != r:
        out["message"] = " ; ".join(m for m in (f"rubrique « {str(rubrique)[:40]} » inconnue : « {NOMS[r]} » ouverte", out.get("message")) if m)
    return out


def menu(actif: str = RUBRIQUE_DEFAUT) -> str:
    """Le menu des rubriques (la page le porte en dur, js/bibliotheque.js allume l'entrée ouverte)."""
    return "".join(f'<button type="button" class="bib-m{" on" if k == actif else ""}" data-rubrique="{k}" aria-pressed="{"true" if k == actif else "false"}">'
                   f'{C.icon(ic)}<span class="bib-mt">{t}</span><span class="bib-ms">{st}</span></button>' for k, t, st, ic in RUBRIQUES)
