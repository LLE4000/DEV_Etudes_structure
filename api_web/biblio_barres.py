# -*- coding: utf-8 -*-
"""La rubrique « BARRES » — « Résistance des barres » — de la Bibliothèque Acier (api_web/biblio_acier.py ;
docs/site/BIBLIOTHEQUES.md § 2.3, révision du 01/12/2026). Une page de consultation rapide pour trois familles :

- « Tige filetée » : acier/tiges.py — la matrice diamètre × classe (M8 à M36 × les sept classes du tableau 3.1
  de l'EN 1993-1-8), F_t,Rd et F_v,Rd (tableau 3.4, plan dans le filetage, §3.6.1(3) pour le filetage), l'applicabilité
  de la méthode à un assemblage acier–acier, et l'outil « Vérifier une tige » (celui des boulons, une source :
  api_web/biblio_boulons._verifier, acier/boulonnerie.verifier) ;
- « Tige DYWIDAG » : acier/dywidag.py — la gamme de coffrage du fabricant, référence par référence : la CHARGE DE SERVICE
  FABRICANT d'abord, la charge maximale publiée (une charge de RUPTURE) et son recalcul dans le détail ; le cisaillement
  « À vérifier selon le montage » (le fabricant ne l'admet pas sur la tige) ;
- « Fer à béton » : beton/bibliotheque/fers.py — BE 500 S (NBN A 24-302) ou B400, la RÉSISTANCE DE CALCUL À L'ELU en
  traction (A_s · f_yd), la règle ELS de la MÉTHODE DU BUREAU (A_s · f_yk / 1,5), l'hypothèse d'ancrage (l_bd du moteur
  des ancrages), le cisaillement selon le montage (joint de reprise : EN 1992-1-1 §6.2.5, beton/bibliotheque/interface.py ;
  goujon : méthode à définir).

Chaque valeur porte son ÉTIQUETTE — « Résistance de calcul à l'ELU », « Charge de service fabricant », « ELS / méthode
Bureau », « Charge de rupture » — et elles ne se mélangent jamais : aucune conversion de l'ELU à l'ELS ni l'inverse. Une
donnée qui manque est dite « À confirmer ».

L'écran : la barre (la famille, la recherche — diamètre, nuance, référence —, et le seul choix qui change le calcul de la
famille : le filetage d'une tige, la nuance d'un fer) ; le cadre — le tableau de la famille à gauche, la FICHE de la ligne
choisie à droite (dessous au téléphone) : les capacités d'abord, en gros, puis les dessins cotés (vue de côté, coupe, profil
du filet), l'outil, et le volet replié « Détail du calcul » (formules et valeurs substituées, hypothèses, sources, référence
exacte du produit) ; « Agrandir la fiche » ouvre les dessins en grand et le détail entier. Ce fichier CHOISIT parmi ce que
les moteurs nomment, COMPOSE ses phrases et FORMATE ses nombres ; il ne calcule rien.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from acier import dywidag as DY
from acier import tiges as TF
from acier.soudures import criteres as CR
from beton.bibliotheque import ancrages as AN
from beton.bibliotheque import fers as FE
from beton.bibliotheque import interface as IF

from . import biblio_acier as BA
from . import biblio_beton as BB
from . import biblio_boulons as BW
from . import biblio_formulaire as BF
from . import commun as C
from . import dessin_biblio_barre as DB

NBSP = C.NBSP
TITRE = "Résistance des barres"
FAMILLES = (("tige", "Tige filetée"), ("dywidag", "Tige DYWIDAG"), ("fer", "Fer à béton"))
NOMS_FAMILLES = dict(FAMILLES)
FAMILLE_DEFAUT = "tige"
RECHERCHE_MAX = 40
# le texte d'exemple de la recherche, et sa forme courte pour le téléphone (un diamètre de tige, une référence DYWIDAG, un
# diamètre de fer : les trois familles)
EXEMPLE_RECHERCHE = "M20 · 8.8 · 20 FA · BE 500 · Ø16"
EXEMPLE_RECHERCHE_COURT = "M20 · 20 FA · Ø16"
TIGE_DEFAUT, CLASSE_DEFAUT = "M16", "8.8"
CONDITIONS = (("bonnes", "bonnes"), ("mediocres", "autres"))
# les ÉTIQUETTES des valeurs (demande du propriétaire, 01/12/2026) — jamais mélangées
ELU = "Résistance de calcul à l'ELU"
SERVICE = "Charge de service fabricant"
BUREAU = "ELS / méthode Bureau"
RUPTURE = "Charge de rupture"
A_CONFIRMER = "À confirmer"
CISAILLEMENT = "Cisaillement"
# les mots de l'outil « Vérifier un boulon », pour une tige filetée (api_web/biblio_boulons.SUJET_BOULON)
SUJET_TIGE = {"titre": "Vérifier une tige", "par": "par tige", "PAR": "PAR TIGE", "ok": "Tige conforme", "nok": "Tige non conforme",
              "seul": "Ce verdict ne porte que sur la tige", "aide_v": "effort de cisaillement par tige, sur son plan (dans le filetage), ELU",
              "aide_t": "effort de traction par tige, ELU, effet de levier compris"}
LIEN_ANCRAGES = "bibliotheque-beton"
SOURCE_GAMMA_M2 = "γ_M2 = 1,25 : ANB belge de l'EN 1993-1-8 — acier/soudures/criteres.py"
SOURCE_TABLEAU_34 = ("EN 1993-1-8:2005 tableau 3.4 : F_t,Rd = 0,9·f_ub·A_s/γ_M2, F_v,Rd = α_v·f_ub·A_s/γ_M2 — par les fonctions des "
                     "moteurs d'assemblage (acier/resistances.py) ; §3.6.1(3) pour le filetage — acier/tiges.py")


# ================================================================================================ les nombres
def kn(x: Optional[float]) -> str:
    """Une résistance CALCULÉE en kN : deux décimales (celles des boulons)."""
    return BW.kn(x)


def kn_publie(x: float) -> str:
    """Une charge PUBLIÉE par le fabricant, écrite comme il l'imprime (90 ; 283)."""
    return C.nb(x, 2)


def mm(x: float, nd: int = 2) -> str:
    return C.nb(x, nd)


def _minuscule(t: str) -> str:
    """Une étiquette en tête de phrase → dans la phrase : sa première lettre seule en minuscule (« ELU » reste écrit)."""
    return t[:1].lower() + t[1:]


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
    passe de l'une à l'autre sans perdre sa ligne ni ses saisies."""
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
    cas = L.choix("cas", tuple(FE.CAS), FE.CAS_DEFAUT)
    # la surface d'un joint de reprise : aucune tant qu'on ne l'a pas choisie (« » ; IF.SURFACE_DEFAUT, lu à l'appel)
    surface = L.choix("surface", ("",) + tuple(IF.SURFACES), IF.SURFACE_DEFAUT or "")
    alpha = L.nombre("alpha", IF.ALPHA_DEFAUT, IF.ALPHA_MIN, IF.ALPHA_MAX)
    beton = L.choix("beton", FE.CLASSES_BETON, FE.BETON_DEFAUT)
    adherence = L.choix("adherence", tuple(k for k, _ in CONDITIONS), "bonnes")
    r = {"famille": famille, "recherche": rech, "tige": tige, "d": TF.diametre(tige), "classe": classe, "filetage": filetage,
         "Fv": Fv, "Ft": Ft, "Fv_t": Fv_t, "Ft_t": Ft_t, "plan": "filet", "article": article, "phi": phi, "nuance": nuance, "cas": cas,
         "surface": surface, "alpha": float(alpha), "beton": beton, "adherence": adherence}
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
        mots, texte = _mots(b["reference"], b["nom"], b["nuance"] or "", f"{b['d_nom']:g}", f"{b['d_filet']:g}", b["remarque"], "dywidag",
                            "inox va" if "VA" in b["reference"] else "")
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


# ================================================================================================ les briques
def _carte(etiquette: str, cls: str, lignes: Sequence[Tuple[str, str, str, str]], note: str = "", large: bool = False) -> str:
    """Une CARTE de capacités, sous son ÉTIQUETTE (« Résistance de calcul à l'ELU »…) : [(symbole, valeur, unité,
    légende)] — une valeur en gros, ou un texte (« À vérifier selon le montage ») ; ``note`` sous les valeurs."""
    corps = ""
    for sym, val, unite, leg in lignes:
        u = f"{NBSP}<small>{unite}</small>" if unite else ""
        texte = not re.match(r"^[\d\s ,.−-]+$", re.sub(r"<[^>]+>", "", val))
        corps += (f'<div><dt>{C.symb_math(sym) if sym else ""}</dt><dd><b{" class=" + chr(34) + "brs-txt" + chr(34) if texte else ""}>{val}</b>{u}'
                  f'{("<i>" + leg + "</i>") if leg else ""}</dd></div>')
    n = f'<p class="brs-cap-n">{note}</p>' if note else ""
    return (f'<section class="brs-cap brs-{cls}{" brs-large" if large else ""}"><h4 class="brs-cap-t">{etiquette}</h4>'
            f'<dl class="brs-cv">{corps}</dl>{n}</section>')


def _figure(svg: str, legende: str, cls: str = "") -> str:
    return f'<figure class="brs-fig{(" " + cls) if cls else ""}">{svg}<figcaption>{legende}</figcaption></figure>'


def _termes_html(termes: Sequence[Dict]) -> str:
    """Les formules avec leurs valeurs substituées, une ligne par terme sur deux rangs : le symbole, le nom, la valeur ;
    puis la règle (formule substituée, source). Lisible au téléphone (aucune colonne de plus)."""
    corps = ""
    for t in termes:
        vt = C.esc(BB._valeur_txt(t["valeur"], t.get("unite", ""), 3))
        u = f'{NBSP}<span class="u">{C.esc(t.get("unite", ""))}</span>' if t.get("unite") else ""
        # un résultat principal : le nom en capitales (la convention de la Bibliothèque Béton) ou « maj » quand le nom
        # porte un sigle qu'une mise en minuscules abîmerait (« ELU », « Working Load »)
        maj = " maj" if t.get("maj") or t["nom"].isupper() else ""
        nom = t["nom"].capitalize() if t["nom"].isupper() else t["nom"]
        corps += (f'<div class="brs-t{maj}"><div class="brs-t1"><span class="s">{C.symb_math(t["symbole"])}</span><span class="nm">{C.esc(nom)}</span>'
                  f'<span class="n">{vt}{u}</span></div><div class="brs-t2">{C.esc(t["regle"])}</div></div>')
    return f'<div class="brs-termes">{corps}</div>'


def _detail(termes: Sequence[Dict], hypotheses: Sequence[str], sources: Sequence[str], reference: str, avert: Sequence[str] = ()) -> str:
    """Le contenu du volet « Détail du calcul » : formules et valeurs substituées, hypothèses, sources, référence exacte
    du produit (le même dans la fiche, replié, et dans « Agrandir la fiche », entier)."""
    hyp = "".join(f"<li>{h}</li>" for h in hypotheses)
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    return (f'<h4 class="bbl-h">Formules et valeurs</h4>{_termes_html(termes)}{av}'
            f'<h4 class="bbl-h">Hypothèses</h4><ul class="brs-hyp">{hyp}</ul>'
            f'<h4 class="bbl-h">Référence du produit</h4><p class="bbl-ref">{reference}</p>'
            f'<h4 class="bbl-h">Sources</h4><div class="bib-pq-s">{BB._sources(*BA._symboles(sources))}</div>')


def _repli(contenu: str) -> str:
    """Le volet replié « Détail du calcul » (le bloc repliable de la Bibliothèque Autres : il reste ouvert d'une fiche à
    l'autre, js/biblio.js)."""
    return BF.repli("Détail du calcul", contenu, "brs-detail")


def _fiche_html(titre: str, sous: str, cartes: str, figures: str, reference: str, outil: str, detail: str, avert: Sequence[str] = ()) -> str:
    """La FICHE de la ligne choisie : en-tête, les capacités (en gros), les dessins, la référence, l'outil, le détail."""
    av = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{a}</span></div>' for a in avert)
    return (f'<aside class="bbl-f brs-f" aria-label="Fiche de la barre">'
            f'<div class="bbl-fh"><div><b>{titre}</b><span>{sous}</span></div>'
            f'<button type="button" class="btn sm" data-pourquoi="1">{C.icon("maximize-2")}<span>Agrandir la fiche</span></button></div>'
            f'<div class="brs-caps">{cartes}</div>{av}<div class="brs-des">{figures}</div>'
            f'<p class="bbl-ref"><b>Référence</b> {reference}</p>{outil}{_repli(detail)}</aside>')


def _pourquoi(titre: str, sous: str, cartes: str, figures: str, detail: str) -> str:
    """« Agrandir la fiche » (le volet) : les dessins en grand, les capacités, le détail entier."""
    return (BA._tete_fiche(titre, sous)
            + f'<div class="bib-pq-b brs-pq"><div class="brs-pq-des">{figures}</div><div class="brs-caps">{cartes}</div>{detail}</div>')


def _seg_cadre(cle: str, libelle: str, valeur: str, options: Sequence[Tuple[str, str]]) -> str:
    return f'<div class="bbl-c"><span class="bbl-cl">{libelle}</span>{BB._segments(cle, valeur, options)}</div>'


def _select_cadre(cle: str, libelle: str, valeur, options: Sequence[Tuple], aide: str = "") -> str:
    t = f' title="{C.esc(aide)}"' if aide else ""
    return f'<label class="bbl-c"{t}><span class="bbl-cl">{libelle}</span>{BB._select(cle, valeur, options)}</label>'


def _vide(rech: str, offres: Sequence[Tuple[Dict, str, int]], quoi: str) -> str:
    """Un tableau vide : ce que la recherche n'a pas trouvé, où elle trouve, et « Effacer la recherche »."""
    bts = "".join(f'<button type="button" class="btn sm"{BB._sel(sel)}>{C.icon("search")}<span>{C.esc(lib)} · {n}</span></button>'
                  for sel, lib, n in offres)
    bts += f'<button type="button" class="btn sm"{BB._sel({"recherche": ""})}>{C.icon("x")}<span>Effacer la recherche</span></button>'
    return (f'<div class="bib-vide brs-vide">{C.icon("search")}<b>Aucune {quoi} ne répond à « {C.esc(rech)} »</b>'
            f'<span>La recherche lit le diamètre (« M20 », « 16 »), la classe ou la nuance (« 8.8 », « BE 500 ») et la référence (« 20 FA »).</span>'
            f'<div class="brs-vide-b">{bts}</div></div>')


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
    g = TF.geometrie(r["d"])
    x = TF.resistances(r["d"], r["classe"], r["filetage"], CR.GAMMA_M2)
    lib_fil, k_fil, regle_fil = TF.FILETAGES[r["filetage"]]
    # ---- le tableau : la matrice diamètre × classe (une case choisit la tige ET la classe)
    inox_note = (f'<p class="brs-inox{" on" if inox else ""}">{C.icon("info")}<span><b>Inox</b> {" · ".join(TF.INOX)} (EN ISO 3506) : '
                 f'<b>{A_CONFIRMER}</b> — les valeurs et les règles de l\'EN 1993-1-4 et de son annexe nationale ne sont pas transcrites '
                 "dans le site ; aucune capacité.</span></p>")
    if lignes and colonnes:
        tete = (f'<th colspan="{len(colonnes)}" title="{C.esc(ELU)} — 1 plan de cisaillement dans le filetage, γ_M2 = {C.nb(CR.GAMMA_M2, 2)} ; '
                f'filetage {lib_fil}">{ELU} · F<sub>t,Rd</sub> · F<sub>v,Rd</sub> · kN</th>')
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
                                f"{nom} {c} : F_t,Rd = {kn(y['Ft_Rd'])} kN ; F_v,Rd = {kn(y['Fv_Rd'])} kN").replace("<td ", '<td data-voir=".brs-f" ', 1)
            corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if d == r["d"] else ""}><th class="nm">{nom}<small>{C.nb(gd["As"], 1)}</small></th>{cases}</tr>'
        table = BB._tableau(th1 + th2, corps, "bib-boulons bbl-mat brs-mat", axes="lc")
        leg = (f'<p class="bbl-leg">Une case : F<sub>t,Rd</sub> (en gras, traction) et F<sub>v,Rd</sub> (1 plan de cisaillement, dans le '
               f'filetage) — γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)}, filetage {lib_fil}{" (× 0,85)" if k_fil != 1 else ""}. Un clic choisit la tige et la classe.</p>')
        t_html = table + leg
    else:
        offres = ailleurs(jets, r)
        t_html = _vide(r["recherche"], offres, "tige") if not inox else ""
    t_html += inox_note
    # ---- la fiche
    titre = f"Tige filetée {r['tige']} · classe {r['classe']}"
    sous = f"{TF.FILETAGE_ISO}, P = {mm(g['P'])} mm · filet {lib_fil}"
    cis = f"cisaillement, 1 plan dans le filetage (A<sub>s</sub> = {C.nb(g['As'], 1)}{NBSP}mm², α<sub>v</sub> = {C.nb(x['alpha_v'], 2)})"
    cartes = _carte(ELU, "elu", [("F_t,Rd", kn(x["Ft_Rd"]), "kN", "traction"), ("F_v,Rd", kn(x["Fv_Rd"]), "kN", cis)],
                    note=f"γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)} · f<sub>ub</sub> = {C.fr(x['fub'], 0)}{NBSP}MPa · f<sub>yb</sub> = {C.fr(x['fyb'], 0)}{NBSP}MPa"
                         + (" · filet taillé non conforme : × 0,85" if k_fil != 1 else ""), large=True)
    ap = TF.applicabilite(r["classe"], r["filetage"])
    marques = {"ok": ("check", "ok"), "reduit": ("check", "red"), "verifier": ("triangle-alert", "ver"), "hors": ("x", "hors")}
    applic = ('<section class="brs-app" aria-label="La méthode s\'applique-t-elle ?"><h4 class="brs-cap-t">Assemblage acier–acier : '
              "EN 1993-1-8, tableau 3.4</h4><ul>"
              + "".join(f'<li class="{marques[a["etat"]][1]}" data-etat="{a["etat"]}">{C.icon(marques[a["etat"]][0])}<span>{C.symb_math(a["texte"])} '
                        f'<small>{C.esc(a["regle"])}</small></span></li>' for a in ap) + "</ul></section>")
    figures = (_figure(DB.vue_tige("brs_vue", g), "Vue de côté — le filet ISO à ses cotes ; la traction aux deux bouts, le cisaillement de part et d'autre du plan cisaillé")
               + _figure(DB.coupe_tige("brs_coupe", g), "Coupe au plan de cisaillement — d, d<sub>2</sub>, d<sub>3</sub> et d<sub>s</sub>, le diamètre de A<sub>s</sub>", "coupe")
               + _figure(DB.profil_filet("brs_profil", g), "Profil du filet ISO (agrandi) — flancs à 60°, crête P/8, fond P/6", "profil"))
    reference = (f"Tige entièrement filetée {r['tige']} (pas gros {mm(g['P'])} mm) — classe {r['classe']} (EN ISO 898-1) — filet {lib_fil}. "
                 f"<b>{A_CONFIRMER}</b> : la norme de produit de la tige (à préciser par le fournisseur).")
    outil, v = BW._verifier(r, x, SUJET_TIGE)
    termes = [
        {"symbole": "d", "nom": "diamètre nominal", "valeur": g["d"], "unite": "mm", "regle": f"désignation {r['tige']}"},
        {"symbole": "P", "nom": "pas gros", "valeur": g["P"], "unite": "mm", "regle": g["source_pas"]},
        {"symbole": "d_2", "nom": "diamètre sur flancs", "valeur": g["d2"], "unite": "mm",
         "regle": f"d − 0,649519 · P = {mm(g['d'])} − 0,649519 × {mm(g['P'])} = {C.nb(g['d2'], 3)} (H = √3/2 · P, d₂ = d − 0,75 · H)"},
        {"symbole": "d_3", "nom": "diamètre à fond de filet", "valeur": g["d3"], "unite": "mm",
         "regle": f"d − 1,226869 · P = {mm(g['d'])} − 1,226869 × {mm(g['P'])} = {C.nb(g['d3'], 3)} (d₁ − H/6)"},
        {"symbole": "A_s", "nom": "SECTION RÉSISTANTE", "valeur": g["As"], "unite": "mm²",
         "regle": f"π/4 · ((d₂ + d₃)/2)² = π/4 × {C.nb(g['ds'], 3)}² = {C.nb(g['As_exacte'], 2)}, arrondie à trois chiffres significatifs — EN ISO 898-1"},
        {"symbole": "f_ub", "nom": "résistance ultime nominale", "valeur": x["fub"], "unite": "MPa",
         "regle": f"classe {r['classe']} : {r['classe'].split('.')[0]} × 100 — tableau 3.1 de l'EN 1993-1-8"},
        {"symbole": "f_yb", "nom": "limite d'élasticité nominale", "valeur": x["fyb"], "unite": "MPa",
         "regle": f"f_ub × {r['classe'].split('.')[1]} / 10 — tableau 3.1"},
        {"symbole": "α_v", "nom": "coefficient du cisaillement (plan dans le filetage)", "valeur": x["alpha_v"], "unite": "",
         "regle": "0,6 pour 4.6, 5.6, 8.8 ; 0,5 pour 4.8, 5.8, 6.8, 10.9 — tableau 3.4"},
        {"symbole": "γ_M2", "nom": "coefficient partiel des assemblages", "valeur": CR.GAMMA_M2, "unite": "", "regle": "ANB belge — acier/soudures/criteres.py"},
        {"symbole": "k", "nom": "facteur du filetage", "valeur": k_fil, "unite": "", "regle": f"{regle_fil} — {TF.SOURCE_FILETAGE}"},
        {"symbole": "F_t,Rd", "nom": "RÉSISTANCE À LA TRACTION", "valeur": x["Ft_Rd"], "unite": "kN",
         "regle": f"k · 0,9 · f_ub · A_s / γ_M2 = {C.nb(k_fil, 2)} × 0,9 × {C.fr(x['fub'], 0)} × {C.nb(g['As'], 1)} / {C.nb(CR.GAMMA_M2, 2)} / 1000 — tableau 3.4"},
        {"symbole": "F_v,Rd", "nom": "RÉSISTANCE AU CISAILLEMENT PAR PLAN", "valeur": x["Fv_Rd"], "unite": "kN",
         "regle": f"k · α_v · f_ub · A_s / γ_M2 = {C.nb(k_fil, 2)} × {C.nb(x['alpha_v'], 2)} × {C.fr(x['fub'], 0)} × {C.nb(g['As'], 1)} / "
                  f"{C.nb(CR.GAMMA_M2, 2)} / 1000 — tableau 3.4, plan dans le filetage"},
    ]
    for k in v["controles"]:
        if k["eta"] is not None:
            termes.append({"symbole": "η", "nom": f"contrôle : {k['cle']}", "valeur": k["eta"], "unite": "",
                           "regle": ("≤ 1 · vérifié" if k["ok"] else "> 1 · dépassé") + " — tableau 3.4"})
    hypotheses = [
        "Assemblage ACIER–ACIER (EN 1993-1-8) : une tige qui ancre dans le béton relève de l'EN 1992-4 et de l'évaluation technique du produit.",
        "Tige filetée sur toute sa longueur : le plan de cisaillement traverse le filetage — section A<sub>s</sub>, α<sub>v</sub> de la classe.",
        f"Filet {lib_fil} : {C.esc(regle_fil)} (§3.6.1(3)).",
        "Trous à jeu normal (§3.6.1(4)) ; un plan de cisaillement par tige ; efforts par tige de la même combinaison ELU, F<sub>t,Ed</sub> avec l'effet de levier.",
        "Classes du tableau 3.1 : la note du tableau permet à une annexe nationale d'en exclure — non relu dans l'ANB belge "
        f"({A_CONFIRMER} pour 4.8, 5.8 et 6.8, que la bibliothèque des assemblages n'avait pas).",
        "Ni pression diamétrale, ni poinçonnement, ni pinces : ce sont des vérifications de l'assemblage (module Assemblages).",
    ]
    sources = [f"{TF.SOURCE_A_S} ; pas gros : {g['source_pas']}", TF.SOURCE_CLASSES,
               f"{SOURCE_TABLEAU_34} ; {SOURCE_GAMMA_M2} ; vérification (trois contrôles du tableau 3.4) : acier/boulonnerie.verifier, l'outil des boulons"]
    detail = _detail(termes, hypotheses, sources, reference)
    fiche = _fiche_html(titre, sous, cartes + applic, figures, reference, outil, detail)
    phrase = (f"{r['tige']} classe {r['classe']} · filet {lib_fil} · F<sub>v,Rd</sub> = {kn(x['Fv_Rd'])}{NBSP}kN (1 plan, filetage) · "
              f"A<sub>s</sub> = {C.nb(g['As'], 1)}{NBSP}mm² · γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)}")
    if v["etat"] in ("ok", "nok"):
        phrase += f" · <b>{'vérifiée' if v['etat'] == 'ok' else 'non vérifiée'} (tige)</b> : η = {BW.eta_txt(v['eta'])}, {v['gouvernant']}"
    compte = f"{len(lignes)} tige{'s' if len(lignes) > 1 else ''} × {len(colonnes)} classe{'s' if len(colonnes) > 1 else ''}"
    return {"t_html": t_html, "fiche": fiche, "cartes": cartes + applic, "figures_g": _figures_grandes("tige", r, g=g), "detail": detail,
            "titre": titre, "sous": sous, "termes": termes, "sources": sources, "phrase": phrase, "compte": compte,
            "val": kn(x["Ft_Rd"]), "sym": "F<sub>t,Rd</sub>", "nom": f"{_minuscule(ELU)} — traction", "fiche_sym": "F_t,Rd", "fiche_val": x["Ft_Rd"],
            "fiche_titre": f"Tige filetée {r['tige']} {r['classe']}", "avert": []}


# ================================================================================================ 2 · la tige DYWIDAG
def _r_dywidag(L: BB.Lecture, r: Dict) -> Dict:
    jets = jetons(r["recherche"])
    montrees = _dywidag_lignes(jets)
    refs = [b["reference"] for b in montrees]
    if refs and r["article"] not in refs:
        r["article"] = refs[0]
        L.out["article"] = r["article"]
    b = DY.barre(r["article"])
    rc = DY.recalcul(r["article"])
    acc = DY.accessoires(r["article"])
    cone = DY.cone_escalade(r["article"])
    # ---- le tableau : une ligne par référence, groupées par gamme ; la référence porte dessous son Ø (nominal / sur
    # filets) et sa nuance (trois colonnes : la liste tient dans la largeur du téléphone)
    if montrees:
        th = ('<tr><th class="nm">Référence<span class="u">Ø nominal/filets · nuance</span></th>'
              + f'<th title="{C.esc(SERVICE)} — traction axiale (« Working Load », p. 3)"><span class="s">Service</span><span class="u">kN · fabricant</span></th>'
              + f'<th title="{C.esc(CISAILLEMENT)} — le fabricant ne l\'admet pas sur la tige (p. 12, p. 15)"><span class="s">Cisaillement</span>'
                '<span class="u">selon le montage</span></th></tr>')
        corps, gamme = "", None
        for x in montrees:
            if x["gamme"] != gamme:
                gamme = x["gamme"]
                gm = DY.GAMMES[gamme]
                corps += f'<tr class="brs-grp"><th colspan="3">{C.esc(gm["nom"])} <small>{C.esc(gm["type"])}</small></th></tr>'
            on = x["reference"] == r["article"]
            nuance = C.esc(x["nuance"]) if x["nuance"] else ('<i class="nc">inox VA · non publiée</i>' if "VA" in x["reference"] else '<i class="nc">nuance non publiée</i>')
            corps += (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"article": x["reference"]})} data-voir=".brs-f">'
                      f'<th class="nm{" cur" if on else ""}">{C.esc(x["reference"])}<span class="brs-sous">Ø {mm(x["d_nom"], 1)}/{mm(x["d_filet"], 1)} · {nuance}</span></th>'
                      f'<td class="brs-v"><b>{kn_publie(x["F_service"])}</b></td><td class="brs-av">à vérifier</td></tr>')
        t_html = (BB._tableau(th, corps, "brs-liste brs-dyw", axes="l")
                  + f'<p class="bbl-leg">{SERVICE} en traction axiale (« Working Load », brochure p. 3). Toutes aussi galvanisées : « …/V ». '
                  "Un clic ouvre la fiche.</p>")
    else:
        t_html = _vide(r["recherche"], ailleurs(jets, r), "tige DYWIDAG")
    # ---- la fiche
    titre = f"{b['nom']} {b['reference']}"
    nuance_txt = b["nuance"] if b["nuance"] else ("inox, nuance « VA » — résistance non publiée" if "VA" in b["reference"] else "nuance non publiée")
    sous = f"Ø {mm(b['d_nom'], 1)}/{mm(b['d_filet'], 1)} mm · {nuance_txt} · {b['type']}"
    cartes = (_carte(SERVICE, "service", [("", kn_publie(b["F_service"]), "kN", "traction axiale (« Working Load », p. 3)")])
              + _carte(RUPTURE, "rupture", [("", kn_publie(b["F_max"]), "kN", "charge maximale publiée (« Max Load », p. 3)")])
              + _carte(CISAILLEMENT, "verifier", [("", DY.A_VERIFIER, "", "le fabricant fait reprendre les efforts transversaux par des cônes, pas par la tige (p. 12, p. 15)")]))
    avert = []
    if acc["serie"] is None:
        acc_txt = f"Accessoires de la 15 VA (inox) : charge de service non donnée « sauf mention » dans la brochure — <b>{A_CONFIRMER}</b>."
    else:
        gov = {"accessoire": f" — <b>l'accessoire gouverne</b> ({kn_publie(acc['F_service'])} &lt; {kn_publie(b['F_service'])} kN)",
               "barre": " — la tige gouverne", "egal": " — égale à celle de la tige"}[acc["gouverne"]]
        exc = "".join(f" ; {C.esc(e[0])} ({C.esc(e[1])}) : {kn_publie(e[2])} kN" for e in acc["exceptions"])
        acc_txt = (f"Écrous et manchons de la série « {C.esc(acc['serie'])}… » : {kn_publie(acc['F_service'])} kN en service, sauf mention "
                   f"({DY.PAGES_ACCESSOIRES}){gov}{exc}.")
        if acc["gouverne"] == "accessoire":
            avert.append(f"Le montage est limité par ses accessoires : {kn_publie(acc['F_service'])} kN en service pour la série « {C.esc(acc['serie'])}… » "
                         f"({DY.PAGES_ACCESSOIRES}), moins que la tige ({kn_publie(b['F_service'])} kN).")
    outil = (f'<section class="bbl-outil brs-acc" aria-label="Le montage"><div class="bbl-oh">{C.icon("info")}<b>Le montage</b>'
             f'<span>{DY.DOCUMENT}</span></div><ul class="brs-hyp"><li>{acc_txt}</li>'
             f"<li>Cisaillement : {C.esc(DY.CISAILLEMENT_P12)}</li>"
             + (f"<li>Cône d'escalade {C.esc(cone[0])} : « Shear Load » publiée {kn_publie(cone[2])} — l'unité imprimée est « mm » : "
                f"<b>{A_CONFIRMER}</b> (kN ?) ; béton d'au moins {C.nb(DY.BETON_CONES)} N/mm² (p. 15). C'est la capacité du cône, pas de la tige.</li>" if cone else "")
             + f"<li>{C.esc(DY.ARRACHEMENT.capitalize())}.</li></ul></section>")
    figures = (_figure(DB.vue_dywidag("brs_vue", b), "Vue de côté — schéma de principe : deux rangées de nervures de filet obliques (la même hélice), "
                       "la bande lisse entre elles ; le pas n'est pas publié")
               + _figure(DB.coupe_dywidag("brs_coupe", b), "Coupe — schéma : le noyau (Ø nominal), les nervures de filet sur deux faces opposées (jusqu'au Ø sur filets), deux bandes lisses entre elles", "coupe"))
    reference = (f"{C.esc(b['nom'])} {C.esc(b['reference'])} — Ø {mm(b['d_nom'], 1)}/{mm(b['d_filet'], 1)} mm — {C.esc(nuance_txt)} ; "
                 f"galvanisée : {C.esc(b['galvanisee'])} ({DY.DOCUMENT}, p. {b['page']})")
    termes = [
        {"symbole": "Ø", "nom": "diamètre nominal / sur filets", "valeur": f"{mm(b['d_nom'], 1)} / {mm(b['d_filet'], 1)}", "unite": "mm", "regle": f"brochure, p. {b['page']}"},
        {"symbole": "", "nom": "nuance", "valeur": b["nuance"] or "non publiée", "unite": "",
         "regle": (f"p. {b['page']} ; f_tk = {C.fr(DY.F_TK, 0)} N/mm²" if b["nuance"] else f"p. {b['page']} — {A_CONFIRMER}")},
        {"symbole": "F_service", "nom": "Charge de service fabricant (Working Load)", "maj": True, "valeur": b["F_service"], "unite": "kN",
         "regle": f"publiée, p. {b['page']}"},
        {"symbole": "F_max", "nom": "charge maximale publiée (Max Load) — charge de rupture", "valeur": b["F_max"], "unite": "kN", "regle": f"publiée, p. {b['page']}"},
        {"symbole": "A", "nom": "section du diamètre nominal", "valeur": rc["A"], "unite": "mm²", "regle": f"π · Ø² / 4 = π × {mm(b['d_nom'], 1)}² / 4"},
    ]
    hypotheses = [f"La charge de service est celle du fabricant, en traction axiale : aucune résistance de calcul à l'ELU n'est publiée, aucune n'est déduite (pas de conversion ELS ↔ ELU).",
                  "La charge maximale publiée est une charge de rupture : elle n'est pas une charge admissible.",
                  f"Le pas et le profil du filet ne sont pas publiés : le dessin est un schéma de principe ({A_CONFIRMER}).",
                  "Cisaillement : non admis sur la tige par le fabricant — à reprendre par un cône (p. 12 à 15) ; à vérifier selon le montage."]
    if rc["nuance_publiee"]:
        e = rc["ecart"] * 100
        termes += [
            {"symbole": "A·f_tk", "nom": "charge de rupture recalculée", "valeur": rc["F_tk"], "unite": "kN",
             "regle": f"A · f_tk = {C.nb(rc['A'], 2)} × {C.fr(DY.F_TK, 0)} / 1000 ; la charge maximale publiée s'en écarte de {C.fr(e, 1)} %"
                      + (f" — {A_CONFIRMER} : la section réelle n'est pas publiée" if abs(e) > 1.0 else "")},
            {"symbole": "A·f_yk", "nom": "charge à la limite d'élasticité de la désignation (calculée, non publiée)", "valeur": rc["F_yk"], "unite": "kN",
             "regle": f"A · {C.fr(DY.F_YK_DESIGNATION, 0)} = {C.nb(rc['A'], 2)} × {C.fr(DY.F_YK_DESIGNATION, 0)} / 1000 — 900 : le premier nombre de « St 900/1100 »"},
        ]
        if abs(rc["ecart"]) > 0.01:
            avert.append(f"Charge maximale publiée {kn_publie(b['F_max'])} kN, recalculée {C.fr(rc['F_tk'], 1)} kN (A · f<sub>tk</sub> sur le Ø nominal) : écart "
                         f"{C.fr(rc['ecart'] * 100, 1)} % — la section réelle n'est pas publiée : {A_CONFIRMER}.")
    else:
        termes.append({"symbole": "", "nom": "charge recalculée", "valeur": "—", "unite": "",
                       "regle": f"nuance non publiée : la charge ne se recalcule pas — {A_CONFIRMER}"})
    termes.append({"symbole": "F_max/F_service", "nom": "rapport charge maximale / charge de service", "valeur": rc["rapport"], "unite": "",
                   "regle": f"{kn_publie(b['F_max'])} / {kn_publie(b['F_service'])} — un constat sur la gamme (2,0 à 2,16), pas une règle"})
    termes.append({"symbole": "", "nom": "masse", "valeur": b["masse"], "unite": "kg/m", "regle": f"publiée, p. {b['page']}"})
    sources = [f"{DY.DOCUMENT} — {DY.SITE} : gamme p. 3, arrachement p. 5, accessoires {DY.PAGES_ACCESSOIRES}, cisaillement p. 12 et 15",
               f"Gamme : {DY.GAMMES[b['gamme']]['nom']} ({DY.GAMMES[b['gamme']]['type']}) — {DY.GAMMES[b['gamme']]['soudure']}",
               "Recalcul : A = π · Ø² / 4 sur le diamètre nominal — acier/dywidag.py"]
    detail = _detail(termes, hypotheses, sources, reference)
    fiche = _fiche_html(titre, sous, cartes, figures, reference, outil, detail, avert)
    phrase = (f"{C.esc(b['reference'])} · Ø {mm(b['d_nom'], 1)}/{mm(b['d_filet'], 1)} · {C.esc(nuance_txt)} · {RUPTURE.lower()} {kn_publie(b['F_max'])}{NBSP}kN "
              f"(publiée) · cisaillement : {DY.A_VERIFIER.lower()}")
    return {"t_html": t_html, "fiche": fiche, "cartes": cartes, "figures_g": _figures_grandes("dywidag", r, b=b), "detail": detail,
            "titre": titre, "sous": sous, "termes": termes, "sources": sources, "phrase": phrase,
            "compte": f"{len(montrees)} référence{'s' if len(montrees) > 1 else ''}",
            "val": kn_publie(b["F_service"]), "sym": "F<sub>service</sub>", "nom": f"{SERVICE.lower()} — traction axiale", "fiche_sym": "F_service",
            "fiche_val": b["F_service"], "fiche_titre": f"Tige DYWIDAG {b['reference']}", "avert": avert}


# ================================================================================================ 3 · le fer à béton
def _cas_court(r: Dict) -> str:
    """Le montage choisi, en court (l'en-tête de la colonne, la bande) : « à définir », « joint rugueuse, α 90° »…"""
    if r["cas"] == "joint":
        if not r["surface"]:
            return "joint, surface à choisir"
        return f"joint, surface {IF.SURFACES[r['surface']][0]}, α {C.nb(r['alpha'], 1)}°"
    return {"a_definir": "à définir", "goujon": "goujon"}[r["cas"]]


# les deux montages et leur méthode — dits tant qu'aucun n'est choisi (une capacité seulement pour un cas défini)
METHODES_CIS = ("joint de reprise — EN 1992-1-1 §6.2.5, éq. (6.25) : la part de la barre A<sub>s</sub> · f<sub>yd</sub> · "
                f"(μ · sin α + cos α), surface et angle choisis ; goujon — {A_CONFIRMER} (aucune méthode citable)")
# le rappel : la part de la barre ne vérifie pas le joint
RAPPEL_JOINT = ("Le joint lui-même se vérifie entier : v<sub>Edi</sub> ≤ v<sub>Rdi</sub> = c · f<sub>ctd</sub> + μ · σ<sub>n</sub> + "
                "ρ · f<sub>yd</sub> · (μ · sin α + cos α) ≤ 0,5 · ν · f<sub>cd</sub> (éq. 6.25) — la cohésion, la compression normale, la "
                "borne et l'aire du joint en font partie. La barre est ancrée de part et d'autre du joint.")


def _r_fer(L: BB.Lecture, r: Dict) -> Dict:
    jets = jetons(r["recherche"])
    montres = _fer_lignes(jets, r["nuance"])
    if montres and r["phi"] not in montres:
        r["phi"] = montres[0]
        L.out["phi"] = r["phi"]
    n = FE.nuance(r["nuance"])
    t = FE.traction(r["phi"], r["nuance"])
    an = FE.ancrage(r["phi"], r["nuance"], r["beton"], r["adherence"])
    cs = FE.cisaillement(r["cas"], r["phi"], r["nuance"], r["surface"], r["alpha"])
    # ---- le tableau : une ligne par diamètre
    if montres:
        th1 = (f'<tr class="r1"><th class="nm" rowspan="2">Ø<span class="u">mm</span></th>'
               f'<th rowspan="2" title="section nominale π · Ø² / 4"><span class="s">A<sub>s</sub></span><span class="u">mm²</span></th>'
               f'<th colspan="2" title="traction — {C.esc(n["nom"])}, f_yk = {C.fr(t["fyk"], 0)} MPa">Traction · kN · {C.esc(n["nom"])}</th>'
               f'<th rowspan="2" title="{C.esc(CISAILLEMENT)} selon le montage"><span class="s">Cisaillement</span><span class="u">kN · {C.esc(_cas_court(r))}</span></th></tr>')
        th2 = (f'<tr class="r2"><th class="k" title="{C.esc(ELU)} : A_s · f_yk / γ_s, γ_s = {C.nb(FE.GAMMA_S, 2)}"><b>N<sub>Rd</sub></b><small>ELU</small></th>'
               f'<th class="k" title="{C.esc(BUREAU)} : A_s · f_yk / {C.nb(FE.GAMMA_S_BUREAU, 2)}, efforts de service"><b>N<sub>ser</sub></b><small>Bureau</small></th></tr>')
        corps = ""
        for d in montres:
            x = FE.traction(d, r["nuance"])
            c = FE.cisaillement(r["cas"], d, r["nuance"], r["surface"], r["alpha"])
            on = d == r["phi"]
            hors = ('<small title="hors de la gamme BE 500 S publiée par Riva (édition 04/2021) : disponibilité à vérifier">*</small>'
                    if r["nuance"] == "BE500S" and not x["dans_gamme_riva"] else "")
            v = f"<b>{kn(c['V'])}</b>" if c["etat"] == "valeur" else ('<i class="nc">à confirmer</i>' if c["etat"] == "a_confirmer" else '<i class="nc">à définir</i>')
            corps += (f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}{BB._sel({"phi": d})} data-voir=".brs-f">'
                      f'<th class="nm{" cur" if on else ""}">{d}{hors}</th><td>{C.fr(x["As"], 0)}</td><td class="brs-v"><b>{kn(x["N_Rd"])}</b></td>'
                      f'<td>{kn(x["N_ser"])}</td><td class="{"brs-v" if c["etat"] == "valeur" else "brs-av"}">{v}</td></tr>')
        riva = (f' * : hors de la gamme BE 500 S publiée par Riva ({", ".join(str(x) for x in FE.RIVA_BE500S["diametres"])}).'
                if r["nuance"] == "BE500S" else "")
        t_html = (BB._tableau(th1 + th2, corps, "brs-liste brs-fer", axes="l")
                  + f'<p class="bbl-leg">N<sub>Rd</sub> : {_minuscule(ELU)} (γ<sub>s</sub> = {C.nb(FE.GAMMA_S, 2)}) ; N<sub>ser</sub> : {BUREAU} (f<sub>yk</sub> / '
                    f'{C.nb(FE.GAMMA_S_BUREAU, 2)}, efforts de service) — jamais l\'une pour l\'autre. Un clic ouvre la fiche.{riva}</p>')
    else:
        t_html = _vide(r["recherche"], ailleurs(jets, r), "barre")
    # ---- la fiche
    titre = f"Fer à béton {n['nom']} · Ø {r['phi']}"
    sous = f"{n['norme']} · {n['produit']} · {n['ec2']}"
    if cs["etat"] == "valeur":
        lig_v = ("V_Rd,s", kn(cs["V"]), "kN", f"cisaillement, joint de reprise, surface {IF.SURFACES[cs['surface']][0]} (μ = {C.nb(cs['mu'], 2)}), α = {C.nb(r['alpha'], 1)}° — "
                                              "la part de la barre (§6.2.5)")
    elif cs["etat"] == "a_confirmer":
        lig_v = ("V", A_CONFIRMER, "", "goujon (effet de goujon) : méthode à définir, aucune valeur")
    elif cs.get("manque") == "surface":
        lig_v = ("V", FE.CAS["a_definir"], "", "joint de reprise (EN 1992-1-1 §6.2.5, éq. 6.25) : choisir ci-dessous la surface du joint — "
                                               "très lisse, lisse, rugueuse ou à clés ; aucune n'est supposée")
    else:
        lig_v = ("V", FE.CAS["a_definir"], "", f"deux montages : {METHODES_CIS} — le choisir ci-dessous")
    cartes = (_carte(ELU, "elu", [("N_Rd", kn(t["N_Rd"]), "kN", f"traction : A<sub>s</sub> · f<sub>yd</sub>, γ<sub>s</sub> = {C.nb(FE.GAMMA_S, 2)}"), lig_v])
              + _carte(BUREAU, "bureau", [("N_ser", kn(t["N_ser"]), "kN", f"traction : A<sub>s</sub> · f<sub>yk</sub> / {C.nb(FE.GAMMA_S_BUREAU, 2)}, sur des efforts de service")])
              + _carte("Hypothèse d'ancrage", "ancrage", [("l_bd", C.fr(an["lbd_retenue"], 0), "mm",
                                                         f"de part et d'autre de la section ({C.fr(an['lbd'], 0)}{NBSP}mm calculés) — {C.esc(r['beton'])}, "
                                                         f"{'bonnes' if r['adherence'] == 'bonnes' else 'autres'} conditions d'adhérence, barre droite tendue, σ<sub>sd</sub> = f<sub>yd</sub>")]))
    lien_q = {"rubrique": "ancrages", "classe": r["beton"], "fyk": int(t["fyk"]), "conditions": r["adherence"]}
    if r["phi"] in AN.DIAMETRES:
        lien_q["phi"] = int(r["phi"])
    lien = f"{LIEN_ANCRAGES}?{urlencode(lien_q)}"
    note_lien = "" if r["phi"] in AN.DIAMETRES else f" (Ø {r['phi']} n'est pas une ligne de ce tableau : l<sub>bd</sub> ci-dessus vient du même moteur)"
    # la surface : les quatre de §6.2.5(2), très lisse d'abord ; tant qu'aucune n'est choisie, « choisir la surface » en tête
    surfaces = ([("", "choisir la surface")] if not r["surface"] else []) + [(k, f"{v[0]} · μ = {C.nb(v[1], 2)}") for k, v in IF.SURFACES.items()]
    champs = (_seg_cadre("cas", "Cisaillement", r["cas"], [(k, {"a_definir": "à définir", "joint": "joint de reprise", "goujon": "goujon"}[k]) for k in FE.CAS])
              + (_select_cadre("surface", "Surface", r["surface"], surfaces, "§6.2.5(2) : " + " ; ".join(f"{v[0]} — {v[2]}" for v in IF.SURFACES.values()))
                 + BW._champ("alpha", "α", C.nb(r["alpha"], 1), "°", "", "angle entre la barre et le plan du joint, de 45° à 90° (§6.2.5(1), figure 6.9) ; "
                             "90° proposé")
                 if r["cas"] == "joint" else ""))
    if cs["etat"] == "valeur":
        res_cis = (f'<p class="brs-res">V<sub>Rd,s</sub> = A<sub>s</sub> · f<sub>yd</sub> · (μ · sin α + cos α) = {C.nb(t["As"], 2)} × {C.nb(t["fyd"], 2)} × '
                   f'({C.nb(cs["mu"], 2)} × sin {C.nb(r["alpha"], 1)}° + cos {C.nb(r["alpha"], 1)}°) / 1000 = <b>{kn(cs["V"])}{NBSP}kN</b></p>'
                   f'<p class="bbl-note">La part de la barre au cisaillement du joint. {RAPPEL_JOINT}</p>')
    elif cs["etat"] == "a_confirmer":
        res_cis = f'<p class="brs-res brs-nc">{C.esc(FE.GOUJON)}.</p>'
    elif cs.get("manque") == "surface":
        res_cis = (f'<p class="brs-res brs-nc">Joint de reprise : choisir la surface du joint ('
                   + " ; ".join(f"{v[0]} μ = {C.nb(v[1], 2)}" for v in IF.SURFACES.values())
                   + " — §6.2.5(2)) et l'angle α (90° proposé, de 45° à 90°) — aucune valeur tant que la surface n'est pas choisie.</p>"
                   f'<p class="bbl-note">{RAPPEL_JOINT}</p>')
    else:
        res_cis = (f'<p class="brs-res brs-nc">{FE.CAS["a_definir"]} : une capacité au cisaillement n\'a de sens que pour un montage dont la méthode '
                   f"est définie. {METHODES_CIS[:1].upper()}{METHODES_CIS[1:]}.</p>"
                   f'<p class="bbl-note">{RAPPEL_JOINT}</p>')
    outil = (f'<section class="bbl-outil" aria-label="Le cisaillement selon le montage"><div class="bbl-oh">{C.icon("calculator")}<b>Le cisaillement selon le montage</b>'
             f'<span>EN 1992-1-1:2004 §6.2.5 · la barre à l\'ELU, f<sub>yd</sub> = f<sub>yk</sub> / {C.nb(FE.GAMMA_S, 2)}</span></div>'
             f'<div class="bbl-in">{champs}</div>{res_cis}</section>'
             f'<section class="bbl-outil" aria-label="L\'ancrage"><div class="bbl-oh">{C.icon("info")}<b>L\'ancrage</b>'
             f'<span>EN 1992-1-1 §8.4 · le moteur des ancrages de la Bibliothèque Béton armé</span></div>'
             f'<div class="bbl-in">{_select_cadre("beton", "Béton", r["beton"], [(c, c) for c in FE.CLASSES_BETON])}'
             f'{_seg_cadre("adherence", "Adhérence", r["adherence"], CONDITIONS)}</div>'
             f'<p class="bbl-note">La barre développe N<sub>Rd</sub> si elle est ancrée sur l<sub>bd</sub> = {C.fr(an["lbd_retenue"], 0)}{NBSP}mm '
             f'de part et d\'autre de la section considérée.{note_lien}</p>'
             f'<a class="btn sm" href="{C.esc(lien)}">{C.icon("arrow-up-right")}<span>Ouvrir Béton › Ancrages{(" · Ø " + str(r["phi"])) if r["phi"] in AN.DIAMETRES else ""}</span></a></section>')
    # le dessin montre le joint et ses efforts en plein quand sa capacité est établie (surface choisie) ; sinon, en tirets
    r["cas_dessin"] = "joint" if cs["etat"] == "valeur" else ("goujon" if r["cas"] == "goujon" else "a_definir")
    figures = (_figure(DB.vue_fer("brs_vue", r["phi"], r["cas_dessin"], r["alpha"]),
                       "Vue de côté — <b>schéma de principe</b> (barre à verrous « 2 chants ») : la géométrie des verrous n'est pas sourcée ; "
                       + ("le cisaillement le long du joint de reprise" if r["cas_dessin"] == "joint" else "le cisaillement selon le montage"))
               + _figure(DB.coupe_fer("brs_coupe", r["phi"]), "Coupe — schéma : le noyau, deux nervures longitudinales, les verrous (cercle en tirets)", "coupe"))
    gamme_riva = t["dans_gamme_riva"] or r["nuance"] != "BE500S"
    avert = [] if gamme_riva else [f"Ø {r['phi']} : hors de la gamme BE 500 S publiée par Riva (édition 04/2021 : "
                                   f"{', '.join(str(x) for x in FE.RIVA_BE500S['diametres'])}) — disponibilité à vérifier."]
    if r["nuance"] == "B400":
        avert.append(f"B400 : la nuance des modules béton du site ; sa désignation belge n'est pas sourcée — {A_CONFIRMER}.")
    reference = (f"Barre à verrous soudable {C.esc(n['nom'])} Ø {r['phi']} — {C.esc(n['norme'])} (certification BENOR : memento Qualiroutes 4.24) — "
                 f"{C.esc(n['ec2'])}" if r["nuance"] == "BE500S" else f"Acier B400 Ø {r['phi']} — désignation belge : {A_CONFIRMER}")
    termes = [
        {"symbole": "A_s", "nom": "section nominale", "valeur": t["As"], "unite": "mm²", "regle": f"π · Ø² / 4 = π × {r['phi']}² / 4 — beton/armatures/tableau.py"},
        {"symbole": "f_yk", "nom": "limite d'élasticité caractéristique", "valeur": t["fyk"], "unite": "MPa",
         "regle": (f"{n['nom']} : R_e,réel = 500 MPa caractéristique et minimale — {FE.RIVA}, p. 2" if r["nuance"] == "BE500S" else "B400 — EN 1992-1-1 §3.2.2")},
        {"symbole": "γ_s", "nom": "coefficient partiel de l'acier (ELU)", "valeur": FE.GAMMA_S, "unite": "", "regle": "EN 1992-1-1 tableau 2.1N — beton/donnees/ec2.py"},
        {"symbole": "f_yd", "nom": "limite d'élasticité de calcul", "valeur": t["fyd"], "unite": "MPa", "regle": f"f_yk / γ_s = {C.fr(t['fyk'], 0)} / {C.nb(FE.GAMMA_S, 2)}"},
        {"symbole": "N_Rd", "nom": "Résistance de calcul en traction (ELU)", "maj": True, "valeur": t["N_Rd"], "unite": "kN",
         "regle": f"A_s · f_yd = {C.nb(t['As'], 2)} × {C.nb(t['fyd'], 2)} / 1000 — la barre ancrée sur l_bd de part et d'autre"},
        {"symbole": "γ_s,bureau", "nom": "coefficient acier ELS de la méthode du bureau", "valeur": FE.GAMMA_S_BUREAU, "unite": "",
         "regle": "« coefficient acier ELS » des modules béton (efforts de service) — beton/donnees/consultation.py"},
        {"symbole": "N_ser", "nom": "ELS / méthode Bureau", "maj": True, "valeur": t["N_ser"], "unite": "kN",
         "regle": f"A_s · f_yk / {C.nb(FE.GAMMA_S_BUREAU, 2)} = {C.nb(t['As'], 2)} × {C.fr(t['fyk'], 0)} / {C.nb(FE.GAMMA_S_BUREAU, 2)} / 1000 — à comparer à un effort de service"},
        {"symbole": "f_bd", "nom": "contrainte d'adhérence de calcul", "valeur": an["fbd"], "unite": "MPa", "regle": f"{r['beton']}, {r['adherence']} conditions — §8.4.2"},
        {"symbole": "l_bd", "nom": "longueur d'ancrage de calcul", "valeur": an["lbd"], "unite": "mm",
         "regle": f"barre droite tendue, σ_sd = f_yd — §8.4.4 ; retenue {C.fr(an['lbd_retenue'], 0)} mm (cm supérieur) — beton/bibliotheque/ancrages.py"},
    ]
    if cs["etat"] == "valeur":
        termes += [{"symbole": "μ", "nom": f"coefficient de frottement, surface {IF.SURFACES[cs['surface']][0]}", "valeur": cs["mu"], "unite": "", "regle": "§6.2.5(2)"},
                   {"symbole": "α", "nom": "angle de la barre sur le plan du joint", "valeur": cs["alpha"], "unite": "°", "regle": "45° ≤ α ≤ 90° — §6.2.5(1)"},
                   {"symbole": "V_Rd,s", "nom": "PART DE LA BARRE AU CISAILLEMENT DU JOINT", "valeur": cs["V"], "unite": "kN",
                    "regle": f"A_s · f_yd · (μ · sin α + cos α) = {C.nb(t['As'], 2)} × {C.nb(t['fyd'], 2)} × {C.nb(cs['facteur'], 4)} / 1000 — éq. (6.25)"}]
    hypotheses = [
        f"Traction : la barre ancrée sur l<sub>bd</sub> de part et d'autre de la section ({C.esc(r['beton'])}, conditions {'bonnes' if r['adherence'] == 'bonnes' else 'autres'}).",
        f"{ELU} et {BUREAU} sont deux méthodes : N<sub>Rd</sub> se compare à un effort de calcul ELU, N<sub>ser</sub> à un effort de service — aucune conversion.",
        "Section nominale π · Ø² / 4 (NBN A 24-302 détermine R<sub>e</sub> sur la section réelle, Riva p. 3 ; le calcul prend la section nominale).",
        "Cisaillement : aucun montage par défaut — une capacité seulement pour un montage dont la méthode est définie (joint de reprise, "
        "§6.2.5 : surface choisie, aucune n'est supposée ; α = 90° proposé) ; goujon : à confirmer.",
    ]
    sources = list(n["sources"]) + ["EN 1992-1-1:2004 tableau 2.1N (γ_s = 1,15) ; méthode du bureau : γ_s = 1,5 sur efforts de service (modules Poutre, Dalle, Prédalle)",
                                    AN.SOURCE, IF.SOURCE]
    detail = _detail(termes, hypotheses, sources, reference)
    fiche = _fiche_html(titre, sous, cartes, figures, reference, outil, detail, avert)
    phrase = (f"{C.esc(n['nom'])} Ø {r['phi']} · A<sub>s</sub> = {C.fr(t['As'], 0)}{NBSP}mm² · {BUREAU} : N<sub>ser</sub> = {kn(t['N_ser'])}{NBSP}kN · "
              f"l<sub>bd</sub> = {C.fr(an['lbd_retenue'], 0)}{NBSP}mm ({C.esc(r['beton'])}) · cisaillement : "
              + (f"{kn(cs['V'])}{NBSP}kN ({C.esc(_cas_court(r))})" if cs["etat"] == "valeur" else C.esc(_cas_court(r))))
    return {"t_html": t_html, "fiche": fiche, "cartes": cartes, "figures_g": _figures_grandes("fer", r), "detail": detail,
            "titre": titre, "sous": sous, "termes": termes, "sources": sources, "phrase": phrase,
            "compte": f"{len(montres)} diamètre{'s' if len(montres) > 1 else ''}",
            "val": kn(t["N_Rd"]), "sym": "N<sub>Rd</sub>", "nom": f"{_minuscule(ELU)} — traction", "fiche_sym": "N_Rd", "fiche_val": t["N_Rd"],
            "fiche_titre": f"Fer à béton {n['nom']} Ø {r['phi']}", "avert": avert}


def _figures_grandes(famille: str, r: Dict, g: Optional[Dict] = None, b: Optional[Dict] = None) -> str:
    """Les dessins de « Agrandir la fiche » (identifiants propres : la fiche du cadre garde les siens)."""
    if famille == "tige":
        return (_figure(DB.vue_tige("brs_vue_g", g, grand=True), "Vue de côté")
                + _figure(DB.coupe_tige("brs_coupe_g", g, grand=True), "Coupe au plan de cisaillement", "coupe")
                + _figure(DB.profil_filet("brs_profil_g", g, grand=True), "Profil du filet ISO", "profil"))
    if famille == "dywidag":
        return (_figure(DB.vue_dywidag("brs_vue_g", b, grand=True), "Vue de côté — schéma de principe")
                + _figure(DB.coupe_dywidag("brs_coupe_g", b, grand=True), "Coupe — schéma", "coupe"))
    return (_figure(DB.vue_fer("brs_vue_g", r["phi"], r.get("cas_dessin", r["cas"]), r["alpha"], grand=True), "Vue de côté — schéma de principe")
            + _figure(DB.coupe_fer("brs_coupe_g", r["phi"], grand=True), "Coupe — schéma", "coupe"))


# ================================================================================================ la rubrique
RENDUS_FAMILLES = {"tige": _r_tige, "dywidag": _r_dywidag, "fer": _r_fer}


def _barre(r: Dict, compte: str) -> str:
    """La barre : la famille, la recherche, le nombre de lignes ; le choix qui change le calcul de la famille (le
    filetage d'une tige, la nuance d'un fer)."""
    # le texte d'exemple : entier au PC et à la tablette ; au téléphone, sa forme courte (data-court, posée par js/biblio.js :
    # la longue y était coupée, « … BE 50 » — relecture du 02/12/2026)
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
    tableau = (f'<div class="bbl brs brs-{r["famille"]}"><div class="bbl-g"><div class="bbl-t">{out["t_html"]}</div>'
               f'{out["fiche"]}</div></div>')
    # (la bande ne répète pas les avertissements : la fiche, à côté du tableau, les porte — la bande garde sa hauteur et le
    #  cadre la sienne ; mesuré à la tablette le 01/12/2026, l'avertissement DYWIDAG la doublait)
    bande = BA._bande(out["val"], "kN", out["sym"], out["nom"], out["phrase"], (), bouton=("maximize-2", "Agrandir la fiche"))
    pourquoi = _pourquoi(f'{out["titre"]} — fiche complète', out["sous"], out["cartes"], out["figures_g"], out["detail"])
    sources = BA._symboles(out["sources"])
    fiche = BA._fiche(out["fiche_titre"], out["fiche_sym"], out["fiche_val"], "kN", p, out["termes"], [BB._texte_brut(s) for s in sources],
                      [BB._texte_brut(a) for a in out["avert"]], texte=out["val"], phrase=out["phrase"])
    return {"titre": TITRE, "barre": _barre(r, out["compte"]), "tableau": tableau, "bande": bande, "pourquoi": pourquoi,
            "sources": BB._sources(*sources), "fiche": fiche, "params": p, "message": L.message()}
