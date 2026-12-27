# -*- coding: utf-8 -*-
"""Les QUATRE charges d'un garde-corps, nommées, et leur nature.

1. q_h — charge linéaire HORIZONTALE sur la main courante, à la hauteur H (au plus 1,20 m) :
   EN 1991-1-1 §6.4, Tableau 6.12, par catégorie d'usage (NBN B 03-004 : q_k,h). Les valeurs
   ci-dessous sont les valeurs RECOMMANDÉES de l'EN ; l'annexe nationale belge peut en fixer
   d'autres : valeur libre toujours possible, la note imprime la valeur retenue et son origine.
   Ou, directement, la charge ponctuelle P qui revient à chaque montant (mode « P »).
2. q_v — charge linéaire VERTICALE sur la main courante (usage du bureau).
3. Q_r — charge PONCTUELLE horizontale sur le remplissage (NBN B 03-004 : Q_k,h2, prise à 0,5 kN).
4. q_r — PRESSION horizontale répartie sur le remplissage (kN/m², usage du bureau).
+. Q — charge PONCTUELLE horizontale en tête, sur la main courante (NBN B 03-004 : Q_k,h1, 1 kN,
   0,5 kN en logement). En option : 0 par défaut (choix du bureau), et l'écran comme la note
   DISENT alors qu'elle n'est pas prise (``Q_NON_PRISE``), avec un bouton qui la pose en cas séparé.

CAS DE CHARGE : par défaut les quatre charges sont des cas DISTINCTS — chacune agit seule
(pratique des normes de garde-corps : les charges de service ne se cumulent pas). L'option
``cumul`` fait agir les charges 1 et 2 ensemble (côté sûr). Les charges 3 et 4 restent toujours
des cas séparés. Q agit avec q_h (« somme ») ou en cas séparé (« max ») : ``methode.comb``.

LES NOMS de la NBN B 03-004:2017 viennent des extraits publics du CSTC (CSTC-Contact 2018/4) : q_k,h
(linéaire), Q_k,h1 (ponctuelle en tête), Q_k,h2 (ponctuelle sur le remplissage), Q_k,v (verticale,
PONCTUELLE, 1 kN : le module prend q_v, répartie). Second audit du 23/12/2026 : « Q_kh,1 » était
écrit pour q_h, et rien ne disait que Q_k,h1 n'était pas prise.

NATURE : la méthode ELS du bureau prend les charges de service telles quelles (contraintes
admissibles) ; la méthode Eurocode les multiplie par γ_Q pour les résistances, et garde les
valeurs de service pour les flèches.
"""
from typing import Dict, List, Optional, Tuple

from acier import ecriture as EC

# (clé, libellé, q_k recommandé EN 1991-1-1 Tab. 6.12 en kN/m, plage de la note du tableau)
CATEGORIES: List[Tuple[str, str, Optional[float], str]] = [
    ("A", "A · habitation", 0.5, "0,2 à 1,0"),
    ("B", "B · bureaux", 0.5, "0,2 à 1,0"),
    ("C1", "C1 · lieux de réunion avec tables (écoles, cafés)", 0.5, "0,2 à 1,0"),
    ("C2-C4", "C2 à C4 · sièges fixes, sans obstacle, activités physiques", 1.0, "0,8 à 1,0"),
    ("D", "D · commerces", 1.0, "0,8 à 1,0"),
    ("C5", "C5 · foules (salles de concert, tribunes, quais)", 3.0, "3,0 à 5,0"),
    ("E", "E · stockage, industrie", 2.0, "0,8 à 2,0"),
    ("ind", "plateforme industrielle (machines)", 0.3, "0,3"),
    ("perso", "valeur libre", None, ""),
]
# L'origine de q_h hors Tableau 6.12 : garde-corps des plateformes et passerelles de machines (EN ISO 14122-3 : 300 N/m
# horizontaux en tête de main courante — valeur à confirmer sur l'édition en vigueur ; sa flèche admissible se saisit en mm)
SOURCES_CAT = {"ind": "EN ISO 14122-3, 0,3 kN/m à confirmer sur l'édition en vigueur"}
CATEGORIE_DEFAUT = "A"
DECIMALES = 2          # une charge (kN, kN/m, kN/m²) s'écrit telle que saisie, deux décimales au moins : dans son champ, l'en-tête,
#                        le dessin (``schemas._charge``) et la note (« q_h = 0,50 kN/m ») — une grandeur, une écriture par écran
QV_DEFAUT = 0.5        # kN/m
QR_DEFAUT = 0.5        # kN/m²
QR_PONCT_DEFAUT = 0.5  # kN (NBN B 03-004, Q_k,h2)
Q_TETE, Q_TETE_LOGEMENT = 1.0, 0.5   # kN (NBN B 03-004, Q_k,h1 : 1 kN ; 0,5 kN en logement, la catégorie A)
H_MAX_APPLICATION = 1200.0   # mm (EN 1991-1-1 §6.4(1))
SOURCE_QH = "EN 1991-1-1 §6.4 Tab. 6.12 (valeur recommandée — l'ANB belge peut en fixer une autre)"
SOURCE_QV = "charge verticale de service sur la main courante, usage du bureau"
SOURCE_QR = "pression de service sur le remplissage, usage du bureau"
SOURCE_QR_PONCT = "charge ponctuelle sur le remplissage, NBN B 03-004 (Q_k,h2)"
_VALEUR_Q = f"{EC.saisie(Q_TETE)} kN ({EC.saisie(Q_TETE_LOGEMENT)} kN en logement), NBN B 03-004"
SOURCE_Q = f"charge ponctuelle horizontale en tête, Q_k,h1 : {_VALEUR_Q}"
Q_NON_PRISE = f"charge ponctuelle en tête non prise : {_VALEUR_Q}"

# Les quatre charges, dans l'ordre de la note : numéro, clé, symbole, nom, unité, norme
CHARGES: List[Dict] = [
    {"n": 1, "cle": "qh", "symbole": "q_h", "nom": "charge linéaire horizontale sur la main courante", "unite": "kN/m",
     "norme": "EN 1991-1-1 §6.4, Tab. 6.12 (NBN B 03-004 : q_k,h)"},
    {"n": 2, "cle": "qv", "symbole": "q_v", "nom": "charge linéaire verticale sur la main courante", "unite": "kN/m",
     "norme": "usage du bureau"},
    {"n": 3, "cle": "Qr", "symbole": "Q_r", "nom": "charge ponctuelle horizontale sur le remplissage", "unite": "kN",
     "norme": "NBN B 03-004 : Q_k,h2"},
    {"n": 4, "cle": "qr", "symbole": "q_r", "nom": "pression horizontale répartie sur le remplissage", "unite": "kN/m²",
     "norme": "usage du bureau"},
]
CAS_LIBELLES = {"1": "cas 1 · q_h seule", "2": "cas 2 · q_v seule", "3": "cas 3 · Q_r seule", "4": "cas 4 · q_r seule", "1+2": "cas 1 + 2 · q_h et q_v cumulées",
                # la charge ponctuelle Q dans le cas des charges horizontales de la main courante : seule, avec q_h, ou — la main courante en
                # cas séparés, dont chaque effet est le plus grand des deux — l'une ou l'autre ; « + 2 » : q_v cumulée
                "1Q": "cas 1 · Q seule", "1+Q": "cas 1 · q_h et Q", "1/Q": "cas 1 · q_h ou Q",
                "1Q+2": "cas 1 + 2 · Q et q_v cumulées", "1+Q+2": "cas 1 + 2 · q_h, Q et q_v cumulées", "1/Q+2": "cas 1 + 2 · q_h ou Q, et q_v cumulées"}


def cas_horizontal(Q: float, avec_q: bool = True, separees: bool = False, cumul: bool = False) -> str:
    """La clé (``CAS_LIBELLES``) d'un cas des charges horizontales de la main courante : q_h (``avec_q``), Q (N ou kN, > 0), les deux,
    ou l'une ou l'autre (``separees`` : la main courante, chaque effet le plus grand des deux) ; ``cumul`` : avec q_v."""
    return ("1" if Q <= 0 else "1/Q" if separees else "1+Q" if avec_q else "1Q") + ("+2" if cumul else "")


def cas_base(cas: str) -> str:
    """Le cas sans sa charge ponctuelle Q : « 1 », « 2 », « 3 », « 4 » ou « 1+2 »."""
    return {"1Q": "1", "1+Q": "1", "1/Q": "1", "1Q+2": "1+2", "1+Q+2": "1+2", "1/Q+2": "1+2"}.get(cas, cas)


def categorie(cle: str) -> Tuple[str, str, Optional[float], str]:
    for c in CATEGORIES:
        if c[0] == cle:
            return c
    return CATEGORIES[-1]


def qh_de_categorie(cle: str) -> Optional[float]:
    return categorie(cle)[2]


def q_tete(ch: Dict) -> float:
    """Q_k,h1 de la NBN B 03-004 (kN) pour la catégorie saisie : 0,5 en logement (A), 1 ailleurs — la valeur que pose le bouton de
    l'avertissement ``Q_NON_PRISE``."""
    return Q_TETE_LOGEMENT if ch.get("categorie") == "A" else Q_TETE


def charges_defaut() -> Dict:
    return {"categorie": CATEGORIE_DEFAUT, "qh": qh_de_categorie(CATEGORIE_DEFAUT), "mode": "q", "P": 1.0,
            "qv": QV_DEFAUT, "Q": 0.0, "qr": QR_DEFAUT, "Qr": QR_PONCT_DEFAUT, "cumul": False}


def normaliser(ch: Dict) -> Dict:
    """Complète une saisie de charges : la catégorie fixe q_h sauf en valeur libre."""
    d = charges_defaut()
    d.update({k: v for k, v in (ch or {}).items() if v is not None})
    cat = d.get("categorie") if d.get("categorie") in {c[0] for c in CATEGORIES} else "perso"
    d["categorie"] = cat
    q_cat = qh_de_categorie(cat)
    if q_cat is not None:
        d["qh"] = q_cat
    # (second audit, 23/12/2026) une charge négative est gardée telle quelle : etat.controle_cas la REFUSE par son nom — comptée 0
    # ici, une poussée saisie « −1 kN/m » (vers l'intérieur) rendait « Conforme » 78 % un garde-corps à 127 %, sans un mot
    d["qh"] = float(d.get("qh") or 0.0)
    d["mode"] = "P" if d.get("mode") == "P" else "q"
    d["cumul"] = bool(d.get("cumul", False))
    for k in ("P", "qv", "Q", "qr", "Qr"):
        d[k] = float(d.get(k) or 0.0)
    return d


def libelle_categorie(cle: str) -> str:
    return categorie(cle)[1]


def origine_qh(ch: Dict) -> str:
    if ch.get("mode") == "P":
        return "charge ponctuelle par montant saisie directement"
    if ch.get("categorie") == "perso":
        return "valeur libre saisie par le bureau"
    if ch.get("categorie") in SOURCES_CAT:
        return f"{libelle_categorie(ch['categorie'])} — {SOURCES_CAT[ch['categorie']]}"
    return f"catégorie {libelle_categorie(ch['categorie'])} — {SOURCE_QH}"


def valeur(ch: Dict, cle: str) -> float:
    return float(ch.get(cle) or 0.0)


def tableau(ch: Dict) -> List[Dict]:
    """Les quatre charges avec leur valeur et leur origine, pour les hypothèses de la note et l'écran."""
    out = []
    for c in CHARGES:
        d = dict(c)
        if c["cle"] == "qh" and ch.get("mode") == "P":
            d.update({"symbole": "P", "nom": "charge ponctuelle horizontale en tête de chaque montant", "unite": "kN", "valeur": ch["P"],
                      "norme": "saisie directe"})
        else:
            d["valeur"] = valeur(ch, c["cle"])
            if c["cle"] == "qh":
                d["norme"] = f"{libelle_categorie(ch['categorie'])} — " + ("valeur libre" if ch["categorie"] == "perso" else
                                                                           SOURCES_CAT.get(ch["categorie"], "Tab. 6.12 EN 1991-1-1, valeur recommandée"))
        out.append(d)
    return out


def ligne_Q(ch: Dict, comb: str) -> List[Dict]:
    """La ligne de la charge ponctuelle Q, à la suite du tableau des quatre charges : son nom de la NBN B 03-004 et comment elle agit ;
    rien quand elle n'est pas prise (l'avertissement ``Q_NON_PRISE`` le dit)."""
    if not ch.get("Q", 0) > 0:
        return []
    return [{"n": "+", "cle": "Q", "symbole": "Q", "nom": "charge ponctuelle horizontale en tête", "unite": "kN", "valeur": ch["Q"],
             "norme": f"NBN B 03-004 : Q_k,h1 — {suite_Q(ch, comb)}"}]


def suite_Q(ch: Dict, comb: Optional[str]) -> str:
    """Comment Q agit (« max » : un cas à part ; « somme » : avec q_h, ou avec P) ; vide sans Q."""
    if not ch.get("Q", 0) > 0 or comb is None:
        return ""
    return ("à part, sans " if comb == "max" else "avec ") + ("P" if ch.get("mode") == "P" else "q_h")


def phrase_cumul(ch: Dict, remplissage: bool = True, comb: Optional[str] = None) -> str:
    """La règle des cas ; ``remplissage`` faux (main courante seule, murale) : les charges 3 et 4 n'ont pas d'objet, il n'y a
    que deux cas (audit du 28/11/2026, GC-16) ; ``comb`` : comment la charge ponctuelle Q agit, quand elle est prise."""
    q = f" ; Q {suite_Q(ch, comb)}" if suite_Q(ch, comb) else ""
    if ch.get("cumul"):
        return ("charges 1 et 2 cumulées (côté sûr) ; charges 3 et 4 en cas séparés" if remplissage else "charges 1 et 2 cumulées (côté sûr)") + q
    return ("quatre cas de charge distincts : chaque charge agit seule, sans cumul" if remplissage
            else "deux cas de charge distincts (q_h, q_v) : chaque charge agit seule, sans cumul") + q


def phrase(ch: Dict) -> str:
    """Une ligne qui dit les charges : « q_h = 0,5 kN/m (catégorie A …), q_v = 0,5 kN/m, … »."""
    def f(v, nd=2):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".").replace(".", ",")
    if ch["mode"] == "P":
        s = f"P = {f(ch['P'])} kN par montant (saisie directe)"
    else:
        s = f"q_h = {f(ch['qh'])} kN/m ({origine_qh(ch)})"
    s += f" · q_v = {f(ch['qv'])} kN/m"
    if ch.get("Q", 0) > 0:
        s += f" · Q = {f(ch['Q'])} kN sur la main courante"
    s += f" · Q_r = {f(ch['Qr'])} kN · q_r = {f(ch['qr'])} kN/m² · {phrase_cumul(ch)}"
    return s
