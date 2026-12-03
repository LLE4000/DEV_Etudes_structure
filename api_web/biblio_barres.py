# -*- coding: utf-8 -*-
"""La rubrique « BARRES » — « Résistance des barres » — de la Bibliothèque Acier (api_web/biblio_acier.py ;
docs/site/BIBLIOTHEQUES.md § 2.3, révisions du 01/12/2026 et du 02/12/2026). Une consultation rapide : en ouvrant l'écran
ou en cliquant une ligne, on IDENTIFIE la barre, on LIT sa capacité en kN et l'on sait À QUEL EFFORT la comparer.

Trois familles (``FAMILLES``) :
- « Tige filetée » : acier/tiges.py — la matrice diamètre × classe (M8 à M36 × les sept classes du tableau 3.1 de
  l'EN 1993-1-8) : la TRACTION ELU (F_t,Rd) et le CISAILLEMENT ELU PAR PLAN (F_v,Rd, plan dans le filetage, sans bras de
  levier) ; « Vérifier mes efforts » — l'outil des boulons, une source (api_web/biblio_boulons._verifier) ;
- « Tige de coffrage » : acier/dywidag.py — les gammes DYWIDAG FA et MUKUSOL, référence par référence : la CHARGE
  ADMISSIBLE FABRICANT (« Working Load ») en traction axiale ; la charge maximale publiée (« Max Load ») dans le volet ;
  aucun cisaillement (la brochure n'en documente aucun pour la tige) ;
- « Fer à béton HA » : beton/bibliotheque/fers.py — la SECTION NOMINALE et la TRACTION ELU (A_s · f_yd), « sous réserve
  d'un ancrage suffisant », et « Vérifier l'ancrage » : l'outil des ancrages de la Bibliothèque Béton armé, le diamètre
  choisi.

La FICHE de la ligne choisie, dans l'ordre : la désignation et la référence commerciale ; un ou deux résultats, leur
libellé complet près du chiffre ; juste dessous, l'hypothèse qui conditionne leur emploi ; un croquis compact (les seules
cotes sourcées ; « Agrandir », la seule commande d'agrandissement, l'ouvre en grand) ; l'outil de la famille ;
« Comparer les valeurs » (replié : la valeur admissible du Bureau, son origine, l'effort auquel la comparer et son
DOMAINE — 03/12/2026 : pour le fer, le rapport ELU / service qu'elle couvre et les deux efforts de service que l'ELU
admet ; pour la tige, le rapport calculé qui peut remplacer 1,5) ;
« Références et hypothèses » (replié, en bas : formules, nuance, section, coefficients, valeur caractéristique,
documents, éditions, pages et liens). Une recherche sans résultat EFFACE la fiche.

Les BASES ne se mélangent jamais : ELU (efforts de calcul), admissible fabricant (efforts de service, conditions du
catalogue), admissible Bureau (efforts de service ; boulons et chevilles : R_d / 1,5 ; armatures : f_yk / 1,5),
caractéristique (sans coefficient : jamais un seuil). Aucun sélecteur ELS / ELU commun aux familles.

Ce fichier CHOISIT parmi ce que les moteurs nomment, COMPOSE ses phrases et FORMATE ses nombres ; il ne calcule rien.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from acier import dywidag as DY
from acier import tiges as TF
from acier.soudures import criteres as CR
from beton.bibliotheque import ancrages as AN
from beton.bibliotheque import fers as FE

from . import biblio_acier as BA
from . import biblio_beton as BB
from . import biblio_boulons as BW
from . import biblio_formulaire as BF
from . import commun as C
from . import dessin_biblio_barre as DB

NBSP = C.NBSP
TITRE = "Résistance des barres"
FAMILLES = (("tige", "Tige filetée"), ("dywidag", "Tige de coffrage"), ("fer", "Fer à béton HA"))
NOMS_FAMILLES = dict(FAMILLES)
FAMILLE_DEFAUT = "tige"
RECHERCHE_MAX = 40
# le texte d'exemple de la recherche, et sa forme courte pour le téléphone (un diamètre de tige, une référence de
# coffrage, un diamètre de fer : les trois familles)
# (« … MUKUSOL … » essayé le 02/12/2026 : 216 px pour 210 dans le champ du PC, de la tablette et du portrait — coupé ;
#  le harnais l'a trouvé, l'exemple qui tenait revient)
EXEMPLE_RECHERCHE = "M20 · 8.8 · 20 FA · BE 500 · Ø16"
EXEMPLE_RECHERCHE_COURT = "M20 · 20 FA · Ø16"
TIGE_DEFAUT, CLASSE_DEFAUT = "M16", "8.8"

# les LIBELLÉS des valeurs (demande du propriétaire, 02/12/2026) : complets, écrits près des chiffres
TRACTION_ELU = "Traction ELU"
CISAILLEMENT_ELU = "Cisaillement ELU par plan"
ADMISSIBLE_FABRICANT = "Charge admissible fabricant"
SECTION_NOMINALE = "Section nominale"
ADMISSIBLE_BUREAU = "Admissible Bureau"
RESISTANCE_ELU = "Résistance ELU"            # la base ELU dans « Comparer les valeurs »
RESERVE_ANCRAGE = "Sous réserve d'un ancrage suffisant"
A_CONFIRMER = "À confirmer"
# l'effort auquel chaque base se compare
EFFORT_ELU = "un effort de calcul ELU"
EFFORT_SERVICE = "un effort de service (non pondéré)"
# les mots de l'outil des boulons pour une tige filetée (api_web/biblio_boulons.SUJET_BOULON) ; le verdict nomme la tige
SUJET_TIGE = {"titre": "Vérifier mes efforts", "par": "par tige", "PAR": "PAR TIGE", "ok": "Tige conforme", "nok": "Tige non conforme",
              "seul": "Ce verdict ne porte que sur la tige", "aide_v": "effort de cisaillement par tige, sur son plan (dans le filetage), ELU",
              "aide_t": "effort de traction par tige, ELU, effet de levier compris"}
LIEN_ANCRAGES = "bibliotheque-beton"
# ce que le clic d'une ligne montre : la fiche, son HAUT (js/biblio.js, data-voir et data-voir-bloc)
VOIR = ' data-voir=".brs-f" data-voir-bloc="start"'


# ================================================================================================ les nombres
def kn(x: Optional[float]) -> str:
    """Une résistance CALCULÉE en kN : deux décimales (celles des boulons)."""
    return BW.kn(x)


def kn_publie(x: float) -> str:
    """Une charge PUBLIÉE par le fabricant, écrite comme il l'imprime (90 ; 283)."""
    return C.nb(x, 2)


def mm(x: float, nd: int = 2) -> str:
    return C.nb(x, nd)


# ================================================================================================ les paramètres
def _tige_nom(v) -> object:
    """« m20 », « 20 », « M 20 » → « M20 » (une adresse tapée à la main) ; le reste tel quel (Lecture le refusera)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"M{int(v)}" if float(v) == int(v) else v
    if isinstance(v, str):
        s = v.strip().upper().replace(" ", "")
        if re.fullmatch(r"M?\d{1,2}", s):
            return "M" + s.lstrip("M")
    return v


def lire(params: Optional[Dict]) -> Tuple[BB.Lecture, Dict]:
    """Les paramètres relus (chaque illisible reprend son défaut, et le dit) : ceux des TROIS familles, toujours — on
    passe de l'une à l'autre sans perdre sa ligne ni ses saisies. (Les paramètres de l'ancien outil du fer — montage,
    surface, angle, béton, adhérence — ne se lisent plus : une adresse ancienne les perd sans erreur.)"""
    p0 = dict(params) if isinstance(params, dict) else {}
    if "tige" in p0:
        p0["tige"] = _tige_nom(p0["tige"])
    L = BB.Lecture(p0)
    famille = L.choix("famille", tuple(k for k, _ in FAMILLES), FAMILLE_DEFAUT)
    rech = L.brut.get("recherche", "")
    rech = "" if rech is None else str(rech)
    if len(rech) > RECHERCHE_MAX:
        L._dit("recherche", f"coupée à {RECHERCHE_MAX} caractères")
        rech = rech[:RECHERCHE_MAX]
    rech = "".join(ch for ch in rech if ch.isprintable())
    L.out["recherche"] = rech
    tige = L.choix("tige", [TF.designation(d) for d in TF.DIAMETRES], TIGE_DEFAUT)
    classe = L.choix("classe", TF.CLASSES, CLASSE_DEFAUT)
    filetage = L.choix("filetage", tuple(TF.FILETAGES), TF.FILETAGE_DEFAUT)
    Fv, Fv_t = BW._effort(L, "Fv")
    Ft, Ft_t = BW._effort(L, "Ft")
    article = L.choix("article", DY.REFERENCES, DY.REFERENCE_DEFAUT)
    phi = L.choix("phi", FE.DIAMETRES, FE.DIAMETRE_DEFAUT)
    nuance = L.choix("nuance", tuple(FE.NUANCES), FE.NUANCE_DEFAUT)
    r = {"famille": famille, "recherche": rech, "tige": tige, "d": TF.diametre(tige), "classe": classe, "filetage": filetage,
         "Fv": Fv, "Ft": Ft, "Fv_t": Fv_t, "Ft_t": Ft_t, "plan": "filet", "article": article, "phi": phi, "nuance": nuance}
    return L, r


# ================================================================================================ la recherche
def jetons(rech: str) -> List[str]:
    """Les mots de la recherche, en minuscules, la virgule décimale lue comme un point (« 26,5 » = « 26.5 »), « Ø » et
    « HA » détachés du diamètre (« Ø16 », « ha16 » → « 16 »)."""
    t = rech.lower().replace(",", ".").replace("ø", " ").replace("⌀", " ")
    t = re.sub(r"\bha(?=\d)", " ", t)
    return [x for x in re.split(r"[\s;]+", t) if x]


def _mots(*textes: str) -> Tuple[set, str]:
    """Les mots d'une ligne (séparés par les blancs, « / », « · », « - » et « (», « ) ») et le texte entier, en minuscules."""
    t = " ".join(textes).lower()
    return set(x for x in re.split(r"[\s/·()\-,]+", t) if x), t


def _trouve(j: str, mots: set, texte: str) -> bool:
    """Un mot de la recherche trouvé dans une ligne : un NOMBRE est un mot entier (« 20 » ne trouve pas « 0105 ») ; un mot
    de lettres, le début d'un mot ou une partie du texte (« fa », « mukus », « be500 »)."""
    if re.fullmatch(r"\d+(\.\d+)?", j):
        return j in mots or (j.endswith(".0") and j[:-2] in mots)
    return j in texte or j.replace(" ", "") in texte.replace(" ", "")


def _tige_cherche(jets: Sequence[str]) -> Tuple[Optional[List[int]], Optional[List[str]], bool, bool]:
    """La recherche lue pour les tiges : (diamètres retenus, classes retenues, inox demandé, la recherche les concerne).
    « M20 », « 20 » : un diamètre ; « 8.8 » : une classe ; « tige », « filetée », « m » : la famille ; « a2 », « a4 »,
    « inox » : l'inox (à confirmer)."""
    ds, cls, inox, autre = [], [], False, False
    for j in jets:
        m = re.fullmatch(r"m?(\d{1,2})", j)
        if m and int(m.group(1)) in TF.PAS:
            ds.append(int(m.group(1)))
        elif j in TF.CLASSES:
            cls.append(j)
        elif j in ("tige", "tiges", "filetée", "filetee", "filetées", "filetees", "m", "iso", "en", "1993-1-8"):
            pass
        elif re.fullmatch(r"(a2|a4)(-\d\d)?|inox", j):
            inox = True
        else:
            autre = True
    return (ds or None), (cls or None), inox, not autre


def _dywidag_lignes(jets: Sequence[str]) -> List[Dict]:
    out = []
    for b in DY.gamme():
        mots, texte = _mots(b["reference"], b["nom"], b["nuance"] or "", f"{b['d_nom']:g}", f"{b['d_filet']:g}", b["remarque"],
                            "dywidag tige coffrage", "inox va" if "VA" in b["reference"] else "")
        if all(_trouve(j, mots, texte) for j in jets):
            out.append(b)
    return out


def _fer_lignes(jets: Sequence[str], nuance: str) -> List[float]:
    n = FE.nuance(nuance)
    nom = n["nom"].lower()
    mots_n, texte_n = _mots(nom, nom.replace(" ", ""), n["ec2"].replace(" ", ""), n["ec2"], n["norme"], "fer béton beton armature barre ha")
    out = []
    for d in FE.DIAMETRES:
        mots, texte = _mots(texte_n, f"{d:g}")
        if all(_trouve(j, mots | mots_n, texte) for j in jets):
            out.append(d)
    return out


def ailleurs(jets: Sequence[str], r: Dict) -> List[Tuple[Dict, str, int]]:
    """Où la recherche trouve quelque chose quand la famille ouverte ne trouve rien : [(paramètres à régler, libellé,
    nombre)] — une autre famille, ou l'autre nuance d'un fer."""
    if not jets:
        return []
    out = []
    ds, cls, _inox, concerne = _tige_cherche(jets)
    if r["famille"] != "tige" and concerne and (ds or cls):
        n = len(ds or TF.DIAMETRES) * len(cls or TF.CLASSES)
        out.append(({"famille": "tige"}, NOMS_FAMILLES["tige"], n))
    if r["famille"] != "dywidag":
        n = len(_dywidag_lignes(jets))
        if n:
            out.append(({"famille": "dywidag"}, NOMS_FAMILLES["dywidag"], n))
    for k in FE.NUANCES:
        if r["famille"] == "fer" and k == r["nuance"]:
            continue
        n = len(_fer_lignes(jets, k))
        if n and (r["famille"] != "fer" or k != r["nuance"]):
            out.append(({"famille": "fer", "nuance": k}, f"{NOMS_FAMILLES['fer']} · {FE.nuance(k)['nom']}", n))
    # (un fer de chaque nuance trouvé par un simple diamètre : une seule proposition, celle de la nuance ouverte)
    vus, propre = set(), []
    for sel, lib, n in out:
        cle = sel["famille"]
        if cle == "fer" and cle in vus:
            continue
        vus.add(cle)
        propre.append((sel, lib, n))
    return propre


# ================================================================================================ les briques de la fiche
def _valeurs(items: Sequence[Tuple[str, str, str, str, str]]) -> str:
    """Les RÉSULTATS de la fiche : [(libellé complet, symbole, valeur, unité, base)] — le libellé et le symbole au-dessus
    du chiffre ; la base (« elu », « fab », « sec ») donne sa couleur."""
    corps = ""
    for lib, sym, val, unite, base in items:
        u = f"{NBSP}<small>{unite}</small>" if unite else ""
        s = f'<span class="brs-sym">{C.symb_math(sym)}</span>' if sym else ""
        corps += f'<div class="brs-val brs-{base}"><dt><span>{lib}</span>{s}</dt><dd><b>{val}</b>{u}</dd></div>'
    return f'<dl class="brs-vals">{corps}</dl>'


def _conditions(lignes: Sequence[str]) -> str:
    """L'HYPOTHÈSE qui conditionne l'emploi des résultats, juste sous eux : quelques lignes courtes."""
    return '<ul class="brs-cond">' + "".join(f"<li>{x}</li>" for x in lignes if x) + "</ul>"


def _figure(svg: str, legende: str, cls: str = "") -> str:
    return f'<figure class="brs-fig{(" " + cls) if cls else ""}">{svg}<figcaption>{legende}</figcaption></figure>'


def _croquis(svg: str, legende: str) -> str:
    """Le CROQUIS compact de la fiche et la seule commande d'agrandissement (« Agrandir » ouvre les dessins en grand)."""
    return (f'<figure class="brs-fig brs-croquis">{svg}<figcaption><span>{legende}</span>'
            f'<button type="button" class="btn sm ghost" data-pourquoi="1" aria-label="Agrandir le croquis">{C.icon("maximize-2")}'
            f'<span>Agrandir</span></button></figcaption></figure>')


def _termes_html(termes: Sequence[Dict]) -> str:
    """Les formules avec leurs valeurs substituées, une ligne par terme sur deux rangs : le symbole, le nom, la valeur ;
    puis la règle (formule substituée, source). Lisible au téléphone (aucune colonne de plus)."""
    corps = ""
    for t in termes:
        # (une force en kN aux deux décimales de la fiche : 87,42 ici comme là-haut, pas 87,418)
        v = t["valeur"]
        vt = (kn(v) if t.get("unite") == "kN" and isinstance(v, (int, float)) and not isinstance(v, bool)
              else C.esc(BB._valeur_txt(v, t.get("unite", ""), 3)))
        u = f'{NBSP}<span class="u">{C.esc(t.get("unite", ""))}</span>' if t.get("unite") else ""
        # un résultat de la fiche : le nom en capitales (la convention de la Bibliothèque Béton) ou « maj » quand le nom
        # porte un sigle qu'une mise en minuscules abîmerait (« ELU », « Working Load »)
        maj = " maj" if t.get("maj") or t["nom"].isupper() else ""
        nom = t["nom"].capitalize() if t["nom"].isupper() else t["nom"]
        corps += (f'<div class="brs-t{maj}"><div class="brs-t1"><span class="s">{C.symb_math(t["symbole"])}</span><span class="nm">{C.esc(nom)}</span>'
                  f'<span class="n">{vt}{u}</span></div><div class="brs-t2">{C.symb_math(t["regle"])}</div></div>')
    return f'<div class="brs-termes">{corps}</div>'


def _references(refs: Sequence[Dict]) -> str:
    """Les DOCUMENTS : l'organisme, le document, son édition, ce qui y est lu (page, tableau, clause) et son lien quand il
    est public (une norme est un texte payant : aucun lien)."""
    lignes = ""
    for d in refs:
        ed = f", {C.esc(d['edition'])}" if d.get("edition") else ""
        lien = (f'<a class="brs-lien-doc" href="{C.esc(d["url"])}" target="_blank" rel="noopener noreferrer">{C.icon("arrow-up-right")}'
                f'<span>Ouvrir le document</span></a>' if d.get("url") else "")
        lignes += (f'<li><b>{C.esc(d["organisme"])}</b> — {C.esc(d["document"])}{ed}<span class="brs-lieu">{C.symb_math(d["lieu"])}</span>'
                   f'{lien}</li>')
    return f'<ul class="brs-refs">{lignes}</ul>'


def _volet(termes: Sequence[Dict], hypotheses: Sequence[str], refs: Sequence[Dict]) -> str:
    """« Références et hypothèses » : replié au chargement, en bas de la fiche (le bloc repliable de la Bibliothèque
    Autres, js/biblio.js : il reste ouvert d'une fiche à l'autre)."""
    hyp = "".join(f"<li>{h}</li>" for h in hypotheses)
    contenu = (f'<h4 class="bbl-h">Formules et valeurs</h4>{_termes_html(termes)}'
               f'<h4 class="bbl-h">Hypothèses</h4><ul class="brs-hyp">{hyp}</ul>'
               f'<h4 class="bbl-h">Documents</h4>{_references(refs)}')
    return BF.repli("Références et hypothèses", contenu, "brs-references")


def _comparer(modes: Sequence[str], bases: Sequence[Tuple[str, str, Sequence[str], str]], note: str) -> str:
    """« Comparer les valeurs » (replié au chargement) : une ligne par BASE — son libellé, l'effort auquel la comparer,
    ses valeurs par mode (traction, cisaillement) — et l'origine de la règle du Bureau."""
    th = "".join(f'<th scope="col">{m}<small>kN</small></th>' for m in modes)
    corps = ""
    for lib, effort, vals, base in bases:
        corps += (f'<tr class="brs-{base}"><th scope="row">{lib}<small>à comparer à {effort}</small></th>'
                  + "".join(f"<td><b>{v}</b></td>" for v in vals) + "</tr>")
    contenu = (f'<table class="brs-cmp"><thead><tr><th scope="col">Valeur</th>{th}</tr></thead><tbody>{corps}</tbody></table>'
               f'<p class="brs-cmp-n">{note}</p>')
    return BF.repli("Comparer les valeurs", contenu, "brs-comparer")


def _fiche_html(cle: str, titre: str, ref: str, valeurs: str, conditions: str, croquis: str, avert: Sequence[str] = (),
                apres: str = "") -> str:
    """La FICHE de la ligne choisie : la désignation et la référence ; les résultats et leur hypothèse, le croquis (côte
    à côte quand la fiche est large) ; les avertissements ; l'outil, « Comparer », « Références et hypothèses ».
    ``data-defile`` / ``data-cle`` : la fiche défile seule dans le cadre et revient EN HAUT quand la barre change
    (js/biblio.js)."""
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    return (f'<aside class="bbl-f brs-f" aria-label="Fiche de la barre" data-defile="fiche" data-cle="{C.esc(cle)}">'
            f'<header class="brs-fh"><h3 class="brs-nom">{titre}</h3><p class="brs-ref">{ref}</p></header>'
            f'<div class="brs-haut"><div class="brs-resu">{valeurs}{conditions}</div>{croquis}</div>{av}{apres}</aside>')


def _fiche_vide(rech: str) -> str:
    """La fiche d'une recherche SANS RÉSULTAT : le résultat précédent est effacé."""
    return (f'<aside class="bbl-f brs-f brs-f-vide" aria-label="Fiche de la barre" data-defile="fiche" data-cle="">'
            f'<p class="brs-aucune">{C.icon("search")}<span>Aucune barre choisie : « {C.esc(rech)} » ne trouve rien dans cette famille.</span></p></aside>')


def _vide(rech: str, offres: Sequence[Tuple[Dict, str, int]], quoi: str) -> str:
    """Un tableau vide : ce que la recherche n'a pas trouvé, où elle trouve, et « Effacer la recherche »."""
    bts = "".join(f'<button type="button" class="btn sm"{BB._sel(sel)}>{C.icon("search")}<span>{C.esc(lib)} · {n}</span></button>'
                  for sel, lib, n in offres)
    bts += f'<button type="button" class="btn sm"{BB._sel({"recherche": ""})}>{C.icon("x")}<span>Effacer la recherche</span></button>'
    return (f'<div class="bib-vide brs-vide">{C.icon("search")}<b>Aucune {quoi} ne répond à « {C.esc(rech)} »</b>'
            f'<span>La recherche lit le diamètre (« M20 », « 16 »), la classe ou la nuance (« 8.8 », « BE 500 ») et la référence (« 20 FA »).</span>'
            f'<div class="brs-vide-b">{bts}</div></div>')


def _sans_resultat(r: Dict, t_html: str, compte: str) -> Dict:
    """La réponse d'une recherche sans résultat : le tableau vide, la fiche effacée, aucun dessin."""
    titre = f"{NOMS_FAMILLES[r['famille']]} : aucune barre choisie"
    return {"t_html": t_html, "fiche": _fiche_vide(r["recherche"]), "figures_g": "", "titre": titre, "sous": "", "termes": [],
            "sources": [], "phrase": f"aucune barre ne répond à « {C.esc(r['recherche'])} »", "compte": compte, "val": "—",
            "sym": "", "fiche_sym": "", "fiche_val": None, "fiche_titre": titre, "avert": []}


def _sources_texte(refs: Sequence[Dict]) -> List[str]:
    """Les documents en une ligne de texte chacun, pour la fiche figée."""
    return [f"{d['organisme']} — {d['document']}{(', ' + d['edition']) if d.get('edition') else ''} — {d['lieu']}"
            + (f" — {d['url']}" if d.get("url") else "") for d in refs]


# ================================================================================================ 1 · la tige filetée
def _r_tige(L: BB.Lecture, r: Dict) -> Dict:
    jets = jetons(r["recherche"])
    ds, cls, inox, concerne = _tige_cherche(jets)
    if jets and not concerne:
        ds, cls = [], []
    lignes = [d for d in TF.DIAMETRES if ds is None or d in ds]
    colonnes = [c for c in TF.CLASSES if cls is None or c in cls]
    if inox and not (ds or cls):
        lignes, colonnes = [], []
    # la sélection suit la recherche : une tige ou une classe que la recherche écarte laisse la place à la première montrée
    if lignes and r["d"] not in lignes:
        r["d"] = lignes[0]
        r["tige"] = TF.designation(lignes[0])
        L.out["tige"] = r["tige"]
    if colonnes and r["classe"] not in colonnes:
        r["classe"] = colonnes[0]
        L.out["classe"] = r["classe"]
    lib_fil, k_fil, regle_fil = TF.FILETAGES[r["filetage"]]
    inox_note = (f'<p class="brs-inox">{C.icon("info")}<span><b>Inox</b> {" · ".join(TF.INOX)} (EN ISO 3506) : <b>{A_CONFIRMER}</b> — '
                 "les valeurs et les règles de l'EN 1993-1-4 et de son annexe nationale ne sont pas transcrites dans le site ; "
                 "aucune capacité.</span></p>" if inox else "")
    compte = f"{len(lignes)} tige{'s' if len(lignes) > 1 else ''} × {len(colonnes)} classe{'s' if len(colonnes) > 1 else ''}"
    if not (lignes and colonnes):
        return _sans_resultat(r, (_vide(r["recherche"], ailleurs(jets, r), "tige") if not inox else "") + inox_note, compte)
    # ---- le tableau : la matrice diamètre × classe (une case choisit la tige ET la classe)
    tete = (f'<th colspan="{len(colonnes)}" title="{C.esc(TRACTION_ELU)} (F_t,Rd) et {C.esc(CISAILLEMENT_ELU.lower())} (F_v,Rd), dans le '
            f'filetage — γ_M2 = {C.nb(CR.GAMMA_M2, 2)} ; filet {lib_fil}">{TRACTION_ELU} F<sub>t,Rd</sub> · cisaillement F<sub>v,Rd</sub> · kN</th>')
    th1 = f'<tr class="r1"><th class="nm" rowspan="2">Tige<span class="u">A<sub>s</sub> · mm²</span></th>{tete}</tr>'
    th2 = '<tr class="r2">' + "".join(f'<th class="k" title="classe {c} : f_yb = {C.fr(TF.f_yb(c), 0)} MPa, f_ub = {C.fr(TF.f_ub(c), 0)} MPa, '
                                      f'α_v = {C.nb(TF.alpha_v(c), 2)}"><b>{c}</b><small>f<sub>ub</sub> {C.fr(TF.f_ub(c), 0)}</small></th>'
                                      for c in colonnes) + "</tr>"
    corps = ""
    for d in lignes:
        nom = TF.designation(d)
        gd = TF.geometrie(d)
        cases = ""
        for c in colonnes:
            y = TF.resistances(d, c, r["filetage"], CR.GAMMA_M2)
            cur = "cur" if (d == r["d"] and c == r["classe"]) else ""
            cases += BB._td(f'<b>{kn(y["Ft_Rd"])}</b><small>{kn(y["Fv_Rd"])}</small>', {"tige": nom, "classe": c}, cur,
                            f"{nom} {c} : traction ELU F_t,Rd = {kn(y['Ft_Rd'])} kN ; cisaillement ELU par plan F_v,Rd = {kn(y['Fv_Rd'])} kN"
                            ).replace("<td ", f"<td{VOIR} ", 1)
        corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if d == r["d"] else ""}><th class="nm">{nom}<small>{C.nb(gd["As"], 1)}</small></th>{cases}</tr>'
    table = BB._tableau(th1 + th2, corps, "bib-boulons bbl-mat brs-mat", axes="lc")
    leg = (f'<p class="bbl-leg">Une case : F<sub>t,Rd</sub> en gras (traction ELU), F<sub>v,Rd</sub> dessous (cisaillement ELU par plan, '
           f'dans le filetage) — γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)}, filet {lib_fil}{" (× 0,85)" if k_fil != 1 else ""}.</p>')
    t_html = table + leg + inox_note
    # ---- la fiche
    g = TF.geometrie(r["d"])
    x = TF.resistances(r["d"], r["classe"], r["filetage"], CR.GAMMA_M2)
    titre = f"Tige filetée {r['tige']} · classe {r['classe']}"
    ref = (f"Tige entièrement filetée {r['tige']} × {mm(g['P'])} (pas gros ISO) · classe {r['classe']} (EN ISO 898-1) · filet {lib_fil}")
    valeurs = _valeurs([(TRACTION_ELU, "F_t,Rd", kn(x["Ft_Rd"]), "kN", "elu"), (CISAILLEMENT_ELU, "F_v,Rd", kn(x["Fv_Rd"]), "kN", "elu")])
    conds = [f"À comparer à {EFFORT_ELU} par tige · assemblage acier–acier (EN 1993-1-8, tableau 3.4)",
             f"Plan de cisaillement dans le filetage : A<sub>s</sub> = {C.nb(g['As'], 1)}{NBSP}mm², un plan, α<sub>v</sub> = {C.nb(x['alpha_v'], 2)}",
             "Sans bras de levier : pièces serrées, la tige ne fléchit pas",
             "Filet taillé non conforme à l'EN 1090 : valeurs × 0,85 (§3.6.1(3))" if k_fil != 1 else "",
             (f"Classe {r['classe']} : son admission par l'annexe nationale belge est à confirmer"
              if r["classe"] in TF.CLASSES_ANB_A_CONFIRMER else "")]
    croquis = _croquis(DB.vue_tige("brs_vue", g), "Pas P et diamètre d (ISO) ; traction, cisaillement au plan")
    sujet = dict(SUJET_TIGE, ok=f"{r['tige']} {r['classe']} conforme", nok=f"{r['tige']} {r['classe']} non conforme")
    outil, v = BW._verifier(r, x, sujet)
    gf = C.nb(TF.GAMMA_F_BUREAU, 1)
    comparer = _comparer(("Traction", "Cisaillement par plan"), (
        (RESISTANCE_ELU, f"{EFFORT_ELU} par tige", (kn(x["Ft_Rd"]), kn(x["Fv_Rd"])), "elu"),
        (ADMISSIBLE_BUREAU, f"{EFFORT_SERVICE} par tige", (kn(x["Ft_adm"]), kn(x["Fv_adm"])), "bur")),
        (f"<b>Origine</b> : {C.symb_math(TF.REGLE_BUREAU)} — F<sub>adm</sub> = F<sub>Rd</sub> / {gf}. <b>Domaine</b> : {C.symb_math(TF.DOMAINE_BUREAU)}. "
         f"<b>Interaction</b> : F<sub>v,ser</sub> / F<sub>v,adm</sub> + F<sub>t,ser</sub> / (1,4 · F<sub>t,adm</sub>) ≤ 1. "
         f"<b>Rapport calculé</b> : {C.symb_math(TF.RAPPORT_CALCULE)}."))
    termes = [
        {"symbole": "d", "nom": "diamètre nominal", "valeur": g["d"], "unite": "mm", "regle": f"désignation {r['tige']}"},
        {"symbole": "P", "nom": "pas gros", "valeur": g["P"], "unite": "mm", "regle": "ISO 261"},
        {"symbole": "d_2", "nom": "diamètre sur flancs", "valeur": g["d2"], "unite": "mm",
         "regle": f"d − 0,649519 · P = {mm(g['d'])} − 0,649519 × {mm(g['P'])} = {C.nb(g['d2'], 3)} (ISO 724)"},
        {"symbole": "d_3", "nom": "diamètre à fond de filet", "valeur": g["d3"], "unite": "mm",
         "regle": f"d − 1,226869 · P = {mm(g['d'])} − 1,226869 × {mm(g['P'])} = {C.nb(g['d3'], 3)}"},
        {"symbole": "A_s", "nom": "Section résistante (plan de cisaillement)", "maj": True, "valeur": g["As"], "unite": "mm²",
         "regle": f"π/4 · ((d₂ + d₃)/2)² = π/4 × {C.nb(g['ds'], 3)}² = {C.nb(g['As_exacte'], 2)}, arrondie à trois chiffres — EN ISO 898-1"},
        {"symbole": "f_ub", "nom": "résistance ultime nominale", "valeur": x["fub"], "unite": "MPa",
         "regle": f"classe {r['classe']} : {r['classe'].split('.')[0]} × 100 — tableau 3.1"},
        {"symbole": "f_yb", "nom": "limite d'élasticité nominale", "valeur": x["fyb"], "unite": "MPa",
         "regle": f"f_ub × {r['classe'].split('.')[1]} / 10 — tableau 3.1"},
        {"symbole": "α_v", "nom": "coefficient du cisaillement (plan dans le filetage)", "valeur": x["alpha_v"], "unite": "",
         "regle": "0,6 pour 4.6, 5.6, 8.8 ; 0,5 pour 4.8, 5.8, 6.8, 10.9 — tableau 3.4"},
        {"symbole": "γ_M2", "nom": "coefficient partiel des assemblages", "valeur": CR.GAMMA_M2, "unite": "", "regle": "NBN EN 1993-1-8 ANB"},
        {"symbole": "k", "nom": "facteur du filetage", "valeur": k_fil, "unite": "", "regle": f"{regle_fil} — {TF.SOURCE_FILETAGE}"},
        {"symbole": "F_t,Rd", "nom": TRACTION_ELU, "maj": True, "valeur": x["Ft_Rd"], "unite": "kN",
         "regle": f"k · 0,9 · f_ub · A_s / γ_M2 = {C.nb(k_fil, 2)} × 0,9 × {C.fr(x['fub'], 0)} × {C.nb(g['As'], 1)} / {C.nb(CR.GAMMA_M2, 2)} / 1000 — tableau 3.4"},
        {"symbole": "F_v,Rd", "nom": CISAILLEMENT_ELU, "maj": True, "valeur": x["Fv_Rd"], "unite": "kN",
         "regle": f"k · α_v · f_ub · A_s / γ_M2 = {C.nb(k_fil, 2)} × {C.nb(x['alpha_v'], 2)} × {C.fr(x['fub'], 0)} × {C.nb(g['As'], 1)} / "
                  f"{C.nb(CR.GAMMA_M2, 2)} / 1000 — tableau 3.4"},
        {"symbole": "F_t,Rk", "nom": "traction caractéristique, sans coefficient partiel — pas un seuil", "valeur": x["Ft_Rk"], "unite": "kN",
         "regle": f"k · 0,9 · f_ub · A_s = F_t,Rd × γ_M2 — l'effort de service ne s'y compare jamais"},
        {"symbole": "F_v,Rk", "nom": "cisaillement caractéristique, sans coefficient partiel — pas un seuil", "valeur": x["Fv_Rk"], "unite": "kN",
         "regle": "k · α_v · f_ub · A_s = F_v,Rd × γ_M2"},
        {"symbole": "γ_F", "nom": "coefficient du Bureau (boulons, chevilles)", "valeur": TF.GAMMA_F_BUREAU, "unite": "",
         "regle": "vérification à l'ELS des modules Garde-corps et Cornière"},
        {"symbole": "F_t,adm", "nom": "traction admissible Bureau", "valeur": x["Ft_adm"], "unite": "kN",
         "regle": f"F_t,Rd / γ_F = {kn(x['Ft_Rd'])} / {gf} — à comparer à un effort de service"},
        {"symbole": "F_v,adm", "nom": "cisaillement admissible Bureau par plan", "valeur": x["Fv_adm"], "unite": "kN",
         "regle": f"F_v,Rd / γ_F = {kn(x['Fv_Rd'])} / {gf} — à comparer à un effort de service"},
    ]
    marques = {"ok": "✓", "reduit": "✓", "verifier": "à vérifier :", "hors": "hors de la méthode :"}
    hypotheses = ([f"{marques[a['etat']]} {C.symb_math(a['texte'])} <small>({C.esc(a['regle'])})</small>" for a in TF.applicabilite(r["classe"], r["filetage"])]
                  + ["Sans bras de levier : les pièces sont serrées l'une contre l'autre. Une fourrure de plus de d/3 réduit F<sub>v,Rd</sub> "
                     "(§3.6.1(12)) ; un jeu ou une tige en console fléchit : hors de ce calcul.",
                     "Efforts par tige, de la même combinaison ; F<sub>t,Ed</sub> avec l'effet de levier (§6.2.4).",
                     "Classes 4.8, 5.8 et 6.8 : la note du tableau 3.1 permet à une annexe nationale d'en exclure — non relu dans l'ANB "
                     f"belge : {A_CONFIRMER}.",
                     "Ni pression diamétrale, ni poinçonnement, ni pinces : ce sont des vérifications de l'assemblage (module Assemblages).",
                     f"Inox ({', '.join(TF.INOX)}) : {A_CONFIRMER} — aucune capacité."])
    refs = list(TF.DOCUMENTS)
    volet = _volet(termes, hypotheses, refs)
    fiche = _fiche_html(f"tige|{r['tige']}|{r['classe']}|{r['filetage']}", titre, ref, valeurs, _conditions(conds), croquis,
                        apres=outil + comparer + volet)
    phrase = (f"{r['tige']} classe {r['classe']} · filet {lib_fil} · {TRACTION_ELU} F<sub>t,Rd</sub> = {kn(x['Ft_Rd'])}{NBSP}kN · "
              f"{CISAILLEMENT_ELU} F<sub>v,Rd</sub> = {kn(x['Fv_Rd'])}{NBSP}kN · A<sub>s</sub> = {C.nb(g['As'], 1)}{NBSP}mm²")
    if v["etat"] in ("ok", "nok"):
        phrase += f" · <b>{'vérifiée' if v['etat'] == 'ok' else 'non vérifiée'} (tige)</b> : η = {BW.eta_txt(v['eta'])}, {v['gouvernant']}"
    return {"t_html": t_html, "fiche": fiche, "figures_g": _figures_grandes("tige", r, g=g), "titre": titre, "sous": ref,
            "termes": termes, "sources": _sources_texte(refs), "phrase": phrase, "compte": compte, "val": kn(x["Ft_Rd"]),
            "sym": "F<sub>t,Rd</sub>", "fiche_sym": "F_t,Rd", "fiche_val": x["Ft_Rd"], "fiche_titre": f"Tige filetée {r['tige']} {r['classe']}",
            "avert": []}


# ================================================================================================ 2 · la tige de coffrage
def _r_dywidag(L: BB.Lecture, r: Dict) -> Dict:
    jets = jetons(r["recherche"])
    montrees = _dywidag_lignes(jets)
    refs_montrees = [b["reference"] for b in montrees]
    compte = f"{len(montrees)} référence{'s' if len(montrees) > 1 else ''}"
    if not montrees:
        return _sans_resultat(r, _vide(r["recherche"], ailleurs(jets, r), "tige de coffrage"), compte)
    if r["article"] not in refs_montrees:
        r["article"] = refs_montrees[0]
        L.out["article"] = r["article"]
    b = DY.barre(r["article"])
    rc = DY.recalcul(r["article"])
    acc = DY.accessoires(r["article"])
    # ---- le tableau : une ligne par référence, groupées par gamme (DYWIDAG FA, MUKUSOL) ; la référence porte dessous son
    # Ø (nominal / sur filets) et sa nuance — deux colonnes : la liste tient dans la largeur du téléphone
    th = ('<tr><th class="nm">Référence<span class="u">Ø nominal/filets · nuance</span></th>'
          f'<th title="{C.esc(ADMISSIBLE_FABRICANT)} — traction axiale (« {DY.LIBELLE_ADMISSIBLE} », brochure p. {DY.PAGE_GAMME})">'
          '<span class="s">Admissible</span><span class="u">kN · fabricant</span></th></tr>')
    corps, gamme = "", None
    for x in montrees:
        if x["gamme"] != gamme:
            gamme = x["gamme"]
            gm = DY.GAMMES[gamme]
            corps += f'<tr class="brs-grp"><th colspan="2">{C.esc(gm["nom"])} <small>{C.esc(gm["type"])}</small></th></tr>'
        on = x["reference"] == r["article"]
        nuance = C.esc(x["nuance"]) if x["nuance"] else ('<i class="nc">inox VA · non publiée</i>' if "VA" in x["reference"] else '<i class="nc">nuance non publiée</i>')
        corps += (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"article": x["reference"]})}{VOIR}>'
                  f'<th class="nm{" cur" if on else ""}">{C.esc(x["reference"])}<span class="brs-sous">Ø {mm(x["d_nom"], 1)}/{mm(x["d_filet"], 1)} · {nuance}</span></th>'
                  f'<td class="brs-v"><b>{kn_publie(x["F_service"])}</b></td></tr>')
    t_html = (BB._tableau(th, corps, "brs-liste brs-dyw", axes="l")
              + f'<p class="bbl-leg">{ADMISSIBLE_FABRICANT} en traction axiale (« {DY.LIBELLE_ADMISSIBLE} », brochure p. {DY.PAGE_GAMME}), '
                "à comparer à un effort de service. Toutes aussi galvanisées : « …/V ».</p>")
    # ---- la fiche
    nuance_txt = b["nuance"] if b["nuance"] else ("inox « VA », nuance non publiée" if "VA" in b["reference"] else "nuance non publiée")
    titre = f"{b['nom']} {b['reference']}"
    ref = (f"Tige de coffrage · Ø {mm(b['d_nom'], 1)}/{mm(b['d_filet'], 1)} mm · {C.esc(nuance_txt)} · {C.esc(b['type'])} · "
           f"galvanisée : {C.esc(b['galvanisee'])}")
    valeurs = _valeurs([(ADMISSIBLE_FABRICANT, "", kn_publie(b["F_service"]), "kN", "fab")])
    avert = []
    if acc["serie"] is None:
        acc_txt = f"Accessoires de la 15 VA (inox) : charge non donnée dans la brochure — {A_CONFIRMER}"
    else:
        # (les accessoires nommés à part, plus faibles : « 200 kN pour 26 E 2002/60 et 26 E 3005/120 »)
        par_charge: Dict[float, List[str]] = {}
        for e in acc["exceptions"]:
            par_charge.setdefault(e[2], []).append(C.esc(e[0]))
        exc = "".join(f", {kn_publie(f)} kN pour {' et '.join(refs_)}" for f, refs_ in par_charge.items())
        acc_txt = (f"Écrous et manchons « {C.esc(acc['serie'])}… » : {kn_publie(acc['F_service'])} kN sauf mention{exc} "
                   f"({DY.PAGES_ACCESSOIRES})")
        if acc["gouverne"] == "accessoire":
            avert.append(f"Le montage est limité par ses accessoires, moins forts que la tige ({kn_publie(b['F_service'])} kN) : {acc_txt}.")
            acc_txt = ""
    conds = [f"Traction axiale, à comparer à {EFFORT_SERVICE} · « {DY.LIBELLE_ADMISSIBLE} », brochure p. {b['page']}",
             "Aucun effort tranchant sur la tige : le fabricant le fait reprendre par des cônes (p. 12 et 15)",
             acc_txt]
    croquis = _croquis(DB.vue_dywidag("brs_vue", b), "Schéma de principe : Ø nominal et Ø sur filets (le pas n'est pas publié) ; traction")
    termes = [
        {"symbole": "Ø", "nom": "diamètre nominal / sur filets", "valeur": f"{mm(b['d_nom'], 1)} / {mm(b['d_filet'], 1)}", "unite": "mm",
         "regle": f"brochure, p. {b['page']}"},
        {"symbole": "", "nom": "nuance", "valeur": b["nuance"] or "non publiée", "unite": "",
         "regle": (f"p. {b['page']} ; f_tk = {C.fr(DY.F_TK, 0)} N/mm²" if b["nuance"] else f"p. {b['page']} — {A_CONFIRMER}")},
        {"symbole": "F_adm", "nom": f"Charge admissible fabricant (« {DY.LIBELLE_ADMISSIBLE} »)", "maj": True, "valeur": b["F_service"], "unite": "kN",
         "regle": f"publiée, p. {b['page']} — traction axiale, effort de service"},
        {"symbole": "F_max", "nom": f"« {DY.LIBELLE_MAX} » — charge maximale publiée, pas un seuil", "valeur": b["F_max"], "unite": "kN",
         "regle": f"publiée, p. {b['page']}"},
        {"symbole": "A", "nom": "section du diamètre nominal", "valeur": rc["A"], "unite": "mm²", "regle": f"π · Ø² / 4 = π × {mm(b['d_nom'], 1)}² / 4"},
    ]
    if rc["nuance_publiee"]:
        e = rc["ecart"] * 100
        termes += [
            {"symbole": "A·f_tk", "nom": "charge de rupture recalculée", "valeur": rc["F_tk"], "unite": "kN",
             "regle": f"A · f_tk = {C.nb(rc['A'], 2)} × {C.fr(DY.F_TK, 0)} / 1000 ; « {DY.LIBELLE_MAX} » s'en écarte de {C.fr(e, 1)} %"
                      + (f" — {A_CONFIRMER} : la section réelle n'est pas publiée" if abs(e) > 1.0 else "")},
            {"symbole": "A·f_yk", "nom": "charge à la limite d'élasticité de la désignation (calculée, non publiée)", "valeur": rc["F_yk"], "unite": "kN",
             "regle": f"A · {C.fr(DY.F_YK_DESIGNATION, 0)} = {C.nb(rc['A'], 2)} × {C.fr(DY.F_YK_DESIGNATION, 0)} / 1000 — 900 : le premier nombre de « St 900/1100 »"},
        ]
    else:
        termes.append({"symbole": "", "nom": "charge recalculée", "valeur": "—", "unite": "",
                       "regle": f"nuance non publiée : la charge ne se recalcule pas — {A_CONFIRMER}"})
    termes += [{"symbole": "F_max/F_adm", "nom": "rapport charge maximale / charge admissible", "valeur": rc["rapport"], "unite": "",
                "regle": f"{kn_publie(b['F_max'])} / {kn_publie(b['F_service'])} — un constat sur la gamme, pas une règle"},
               {"symbole": "", "nom": "masse", "valeur": b["masse"], "unite": "kg/m", "regle": f"publiée, p. {b['page']}"}]
    hypotheses = [f"« {DY.LIBELLE_ADMISSIBLE} » : la charge admissible du fabricant, en traction axiale, dans les conditions de la brochure ; "
                  "aucune résistance de calcul à l'ELU n'est publiée, aucune n'est déduite (pas de conversion ELS ↔ ELU).",
                  f"« {DY.LIBELLE_MAX} » : la charge maximale publiée (une charge de rupture) — elle n'est pas une charge admissible.",
                  f"Cisaillement : {C.esc(DY.CISAILLEMENT_P12)} — aucune valeur pour la tige.",
                  f"Le pas et le profil du filet ne sont pas publiés : le croquis est un schéma de principe ({A_CONFIRMER}).",
                  f"Ancrage dans le béton (plaques d'ancrage) : hors de cette fiche — {C.esc(DY.ARRACHEMENT)}.",
                  f"Soudure : {C.esc(DY.GAMMES[b['gamme']]['soudure'])}."]
    if rc["nuance_publiee"] and abs(rc["ecart"]) > 0.01:
        avert.append(f"« {DY.LIBELLE_MAX} » publiée {kn_publie(b['F_max'])} kN, recalculée {C.fr(rc['F_tk'], 1)} kN (A · f<sub>tk</sub> sur le Ø nominal) : "
                     f"écart {C.fr(rc['ecart'] * 100, 1)} % — la section réelle n'est pas publiée : {A_CONFIRMER}.")
    refs = list(DY.DOCUMENTS)
    fiche = _fiche_html(f"dywidag|{b['reference']}", titre, ref, valeurs, _conditions(conds), croquis, avert, apres=_volet(termes, hypotheses, refs))
    phrase = (f"{C.esc(b['reference'])} · Ø {mm(b['d_nom'], 1)}/{mm(b['d_filet'], 1)} · {C.esc(nuance_txt)} · {ADMISSIBLE_FABRICANT.lower()} "
              f"{kn_publie(b['F_service'])}{NBSP}kN (« {DY.LIBELLE_ADMISSIBLE} »), traction axiale, effort de service")
    return {"t_html": t_html, "fiche": fiche, "figures_g": _figures_grandes("dywidag", r, b=b), "titre": titre, "sous": ref,
            "termes": termes, "sources": _sources_texte(refs), "phrase": phrase, "compte": compte, "val": kn_publie(b["F_service"]),
            "sym": "F<sub>adm</sub>", "fiche_sym": "F_adm", "fiche_val": b["F_service"], "fiche_titre": f"Tige de coffrage {b['reference']}",
            "avert": avert}


# ================================================================================================ 3 · le fer à béton
def _lien_ancrage(r: Dict, fyk: float) -> str:
    """« Vérifier l'ancrage » : l'outil des ancrages de la Bibliothèque Béton armé, le diamètre et la nuance choisis (le
    diamètre seulement s'il est une ligne de son tableau)."""
    q = {"rubrique": "ancrages", "fyk": int(fyk)}
    if r["phi"] in AN.DIAMETRES:
        q["phi"] = int(r["phi"])
    lib = f"Vérifier l'ancrage{(' · Ø ' + str(r['phi'])) if r['phi'] in AN.DIAMETRES else ''}"
    return (f'<a class="btn sm brs-ancrage" href="{C.esc(LIEN_ANCRAGES + "?" + urlencode(q))}">{C.icon("arrow-up-right")}'
            f'<span>{lib}</span></a>')


def _r_fer(L: BB.Lecture, r: Dict) -> Dict:
    jets = jetons(r["recherche"])
    montres = _fer_lignes(jets, r["nuance"])
    compte = f"{len(montres)} diamètre{'s' if len(montres) > 1 else ''}"
    if not montres:
        return _sans_resultat(r, _vide(r["recherche"], ailleurs(jets, r), "barre"), compte)
    if r["phi"] not in montres:
        r["phi"] = montres[0]
        L.out["phi"] = r["phi"]
    n = FE.nuance(r["nuance"])
    t = FE.traction(r["phi"], r["nuance"])
    # ---- le tableau : une ligne par diamètre — la section et la traction ELU
    th = (f'<tr><th class="nm">Ø<span class="u">mm</span></th>'
          f'<th title="{C.esc(SECTION_NOMINALE)} π · Ø² / 4"><span class="s">A<sub>s</sub></span><span class="u">mm²</span></th>'
          f'<th title="{C.esc(TRACTION_ELU)} — {C.esc(n["nom"])}, A_s · f_yk / γ_s, γ_s = {C.nb(FE.GAMMA_S, 2)}"><span class="s">{TRACTION_ELU}</span>'
          f'<span class="u">N<sub>Rd</sub> · kN</span></th></tr>')
    corps = ""
    for d in montres:
        x = FE.traction(d, r["nuance"])
        on = d == r["phi"]
        hors = ('<small title="hors de la gamme BE 500 S publiée par Riva (édition 04/2021) : disponibilité à vérifier">*</small>'
                if r["nuance"] == "BE500S" and not x["dans_gamme_riva"] else "")
        corps += (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"phi": d})}{VOIR}>'
                  f'<th class="nm{" cur" if on else ""}">{d}{hors}</th><td>{C.fr(x["As"], 0)}</td><td class="brs-v"><b>{kn(x["N_Rd"])}</b></td></tr>')
    riva = (f' * : hors de la gamme BE 500 S publiée par Riva ({", ".join(str(x) for x in FE.RIVA_BE500S["diametres"])}).'
            if r["nuance"] == "BE500S" else "")
    t_html = (BB._tableau(th, corps, "brs-liste brs-fer", axes="l")
              + f'<p class="bbl-leg">{TRACTION_ELU} : A<sub>s</sub> · f<sub>yk</sub> / γ<sub>s</sub>, γ<sub>s</sub> = {C.nb(FE.GAMMA_S, 2)} — '
                f'{RESERVE_ANCRAGE.lower()}.{riva}</p>')
    # ---- la fiche
    titre = f"Fer à béton HA {n['nom']} · Ø {r['phi']}"
    ref = (f"Barre à verrous soudable {C.esc(n['nom'])} ({C.esc(n['norme'])}) · {C.esc(n['ec2'])}" if r["nuance"] == "BE500S"
           else f"Acier {C.esc(n['nom'])} · désignation belge {A_CONFIRMER.lower()}")
    valeurs = _valeurs([(SECTION_NOMINALE, "A_s", C.nb(t["As"], 2), "mm²", "sec"), (TRACTION_ELU, "N_Rd", kn(t["N_Rd"]), "kN", "elu")])
    conds = [f'<span class="brs-reserve"><b>{RESERVE_ANCRAGE}</b>{_lien_ancrage(r, t["fyk"])}</span>',
             f"À comparer à {EFFORT_ELU} de traction · A<sub>s</sub> · f<sub>yk</sub> / γ<sub>s</sub>, f<sub>yk</sub> = "
             f"{C.fr(t['fyk'], 0)}{NBSP}MPa, γ<sub>s</sub> = {C.nb(FE.GAMMA_S, 2)}"]
    if r["nuance"] == "B400":
        conds.append(f"B400 : la nuance des modules béton du site ; sa désignation belge n'est pas sourcée — {A_CONFIRMER}")
    croquis = _croquis(DB.vue_fer("brs_vue", r["phi"]), "Schéma de principe : Ø nominal (les verrous ne sont pas cotés) ; traction")
    avert = ([] if (t["dans_gamme_riva"] or r["nuance"] != "BE500S") else
             [f"Ø {r['phi']} : hors de la gamme BE 500 S publiée par Riva (édition 04/2021 : "
              f"{', '.join(str(x) for x in FE.RIVA_BE500S['diametres'])}) — disponibilité à vérifier."])
    gb = C.nb(FE.GAMMA_S_BUREAU, 1)
    comparer = _comparer(("Traction",), (
        (RESISTANCE_ELU, f"{EFFORT_ELU} de traction", (kn(t["N_Rd"]),), "elu"),
        (ADMISSIBLE_BUREAU, f"{EFFORT_SERVICE} de traction", (kn(t["N_ser"]),), "bur")),
        (f"<b>Origine</b> : {C.symb_math(FE.REGLE_BUREAU)} — N<sub>adm</sub> = A<sub>s</sub> · f<sub>yk</sub> / {gb}. Le 1,5 porte sur f<sub>yk</sub>, "
         f"pas sur N<sub>Rd</sub>. <b>Domaine</b> : {C.symb_math(FE.DOMAINE_BUREAU)}. Pour cette barre, l'ELU admet {kn(t['N_ser_elu_G'])}{NBSP}kN de "
         f"service avec des actions permanentes seules et {kn(t['N_ser_elu_Q'])}{NBSP}kN avec des actions variables seules. {RESERVE_ANCRAGE}."))
    termes = [
        {"symbole": "A_s", "nom": SECTION_NOMINALE, "maj": True, "valeur": t["As"], "unite": "mm²", "regle": f"π · Ø² / 4 = π × {r['phi']}² / 4"},
        {"symbole": "f_yk", "nom": "limite d'élasticité caractéristique", "valeur": t["fyk"], "unite": "MPa",
         "regle": (f"{n['nom']} : R_e = 500 MPa, caractéristique et minimale — Riva, p. 2" if r["nuance"] == "BE500S" else "B400 — EN 1992-1-1 §3.2.2")},
        {"symbole": "γ_s", "nom": "coefficient partiel de l'acier (ELU)", "valeur": FE.GAMMA_S, "unite": "", "regle": "EN 1992-1-1 tableau 2.1N"},
        {"symbole": "f_yd", "nom": "limite d'élasticité de calcul", "valeur": t["fyd"], "unite": "MPa", "regle": f"f_yk / γ_s = {C.fr(t['fyk'], 0)} / {C.nb(FE.GAMMA_S, 2)}"},
        {"symbole": "N_Rd", "nom": TRACTION_ELU, "maj": True, "valeur": t["N_Rd"], "unite": "kN",
         "regle": f"A_s · f_yd = {C.nb(t['As'], 2)} × {C.nb(t['fyd'], 2)} / 1000 — sous réserve d'un ancrage suffisant"},
        {"symbole": "N_k", "nom": "traction caractéristique, sans coefficient partiel — pas un seuil", "valeur": t["N_k"], "unite": "kN",
         "regle": f"A_s · f_yk = {C.nb(t['As'], 2)} × {C.fr(t['fyk'], 0)} / 1000 = N_Rd × γ_s — l'effort de service ne s'y compare jamais"},
        {"symbole": "γ_s,Bureau", "nom": "« coefficient acier ELS » du Bureau", "valeur": FE.GAMMA_S_BUREAU, "unite": "",
         "regle": "modules Poutre, Dalle et Prédalle, sur des efforts de service"},
        {"symbole": "N_adm", "nom": "traction admissible Bureau", "valeur": t["N_ser"], "unite": "kN",
         "regle": f"A_s · f_yk / {gb} = {C.nb(t['As'], 2)} × {C.fr(t['fyk'], 0)} / {gb} / 1000 — à comparer à un effort de service"},
        {"symbole": "", "nom": "masse", "valeur": FE.masse(r["phi"]), "unite": "kg/m", "regle": "tableau des armatures du Bureau (ρ = 7 860 kg/m³)"},
    ]
    hypotheses = [f"{RESERVE_ANCRAGE} de part et d'autre de la section : la longueur d'ancrage se vérifie dans l'outil « Ancrages » de la "
                  "Bibliothèque Béton armé.",
                  "La barre seule : ni joint de reprise, ni effet de goujon (vérifications du béton armé).",
                  "Section nominale π · Ø² / 4 (la NBN A 24-302 détermine R<sub>e</sub> sur la section réelle, Riva p. 3 ; le calcul prend "
                  "la section nominale).",
                  "Traction ELU, admissible Bureau et valeur caractéristique sont trois bases distinctes : aucune ne se convertit en une autre."]
    refs = list(FE.DOCUMENTS.get(r["nuance"], ())) + list(FE.DOCUMENTS["commun"])
    fiche = _fiche_html(f"fer|{r['nuance']}|{r['phi']}", titre, ref, valeurs, _conditions(conds), croquis, avert,
                        apres=comparer + _volet(termes, hypotheses, refs))
    phrase = (f"{C.esc(n['nom'])} Ø {r['phi']} · {SECTION_NOMINALE.lower()} A<sub>s</sub> = {C.fr(t['As'], 0)}{NBSP}mm² · {TRACTION_ELU} "
              f"N<sub>Rd</sub> = {kn(t['N_Rd'])}{NBSP}kN · {RESERVE_ANCRAGE.lower()}")
    return {"t_html": t_html, "fiche": fiche, "figures_g": _figures_grandes("fer", r), "titre": titre, "sous": ref,
            "termes": termes, "sources": _sources_texte(refs), "phrase": phrase, "compte": compte, "val": kn(t["N_Rd"]),
            "sym": "N<sub>Rd</sub>", "fiche_sym": "N_Rd", "fiche_val": t["N_Rd"], "fiche_titre": f"Fer à béton HA {n['nom']} Ø {r['phi']}",
            "avert": avert}


def _figures_grandes(famille: str, r: Dict, g: Optional[Dict] = None, b: Optional[Dict] = None) -> str:
    """Les dessins de « Agrandir » (identifiants propres : la fiche du cadre garde les siens)."""
    if famille == "tige":
        return (_figure(DB.vue_tige("brs_vue_g", g, grand=True), "Vue de côté — le filet ISO à ses cotes ; la traction aux deux bouts, "
                        "le cisaillement de part et d'autre du plan cisaillé")
                + _figure(DB.coupe_tige("brs_coupe_g", g, grand=True), "Coupe au plan de cisaillement — d, d<sub>2</sub>, d<sub>3</sub> et "
                          "d<sub>s</sub>, le diamètre de A<sub>s</sub>", "coupe")
                + _figure(DB.profil_filet("brs_profil_g", g, grand=True), "Profil du filet ISO — flancs à 60°, crête P/8, fond P/6", "profil"))
    if famille == "dywidag":
        return (_figure(DB.vue_dywidag("brs_vue_g", b, grand=True), "Vue de côté — schéma de principe : deux rangées de nervures de filet, "
                        "la bande lisse entre elles ; le pas n'est pas publié")
                + _figure(DB.coupe_dywidag("brs_coupe_g", b, grand=True), "Coupe — schéma : le noyau (Ø nominal), les nervures de filet sur "
                          "deux faces (jusqu'au Ø sur filets)", "coupe"))
    return (_figure(DB.vue_fer("brs_vue_g", r["phi"], grand=True), "Vue de côté — schéma de principe d'une barre à verrous « 2 chants »")
            + _figure(DB.coupe_fer("brs_coupe_g", r["phi"], grand=True), "Coupe — schéma : le noyau, deux nervures longitudinales, "
                      "les verrous (cercle en tirets)", "coupe"))


# ================================================================================================ la rubrique
RENDUS_FAMILLES = {"tige": _r_tige, "dywidag": _r_dywidag, "fer": _r_fer}


def _barre(r: Dict, compte: str) -> str:
    """La barre : la famille, la recherche, le nombre de lignes ; le choix qui change le calcul de la famille (le
    filetage d'une tige, la nuance d'un fer)."""
    # le texte d'exemple : entier au PC et à la tablette ; au téléphone, sa forme courte (data-court, posée par js/biblio.js)
    rech = (f'<span class="bib-p bib-p-rech"><div class="field text bib-txt">{C.icon("search")}<input type="search" data-param="recherche" '
            f'value="{C.esc(r["recherche"])}" placeholder="{EXEMPLE_RECHERCHE}" data-court="{EXEMPLE_RECHERCHE_COURT}" maxlength="{RECHERCHE_MAX}" '
            'spellcheck="false" autocomplete="off" aria-label="Rechercher une barre : diamètre, classe ou nuance, référence"></div></span>')
    propre = ""
    if r["famille"] == "tige":
        propre = BA._bloc("Filetage", BB._segments("filetage", r["filetage"], [(k, v[0]) for k, v in TF.FILETAGES.items()]),
                          "§3.6.1(3) : filet roulé (normes du groupe 4) ou taillé conforme à l'EN 1090 — valeurs du tableau 3.4 ; taillé non conforme — × 0,85")
    elif r["famille"] == "fer":
        propre = BA._bloc("Nuance", BB._segments("nuance", r["nuance"], [(k, v["nom"]) for k, v in FE.NUANCES.items()]),
                          "BE 500 S (NBN A 24-302) : f_yk = 500 MPa, haute ductilité ; B400 : f_yk = 400 MPa")
    return BB._barre(BA._bloc("Famille", BB._segments("famille", r["famille"], FAMILLES)) + rech + propre
                     + f'<span class="bib-compte" aria-live="polite">{C.esc(compte)}</span>')


def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    L, r = lire(params)
    out = RENDUS_FAMILLES[r["famille"]](L, r)
    p = L.out
    # le tableau défile SEUL dans le cadre (data-defile), la fiche à côté aussi : il garde sa position d'une barre à l'autre
    # de la même famille (js/biblio.js)
    tableau = (f'<div class="bbl brs brs-{r["famille"]}"><div class="bbl-g"><div class="bbl-t" data-defile="tableau" '
               f'data-cle="{r["famille"]}">{out["t_html"]}</div>{out["fiche"]}</div></div>')
    # « Agrandir » (le volet) : les dessins en grand — la seule commande d'agrandissement est sur le croquis de la fiche
    pourquoi = (BA._tete_fiche(f"Croquis — {out['titre']}", out["sous"]) + f'<div class="bib-pq-b brs-pq"><div class="brs-pq-des">{out["figures_g"]}</div></div>'
                if out["figures_g"] else "")
    sources = BA._symboles(out["sources"])
    fiche = (BA._fiche(out["fiche_titre"], out["fiche_sym"], out["fiche_val"], "kN", p, out["termes"], [BB._texte_brut(s) for s in sources],
                       [BB._texte_brut(a) for a in out["avert"]], texte=out["val"], phrase=out["phrase"]) if out["fiche_val"] is not None else None)
    # (ni bande ni sources au bas de la page : la fiche porte la valeur, et ses documents dans « Références et hypothèses » —
    #  la bande vide se cache, css/bibliotheque-acier.css)
    return {"titre": TITRE, "barre": _barre(r, out["compte"]), "tableau": tableau, "bande": "", "pourquoi": pourquoi,
            "sources": "", "fiche": fiche, "params": p, "message": L.message()}
