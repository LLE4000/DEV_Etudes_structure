# -*- coding: utf-8 -*-
"""Le module « Garde-corps » du site : l'état d'une note (celui du moteur, acier/garde_corps/etat), les champs de
saisie, le résultat, la grande fenêtre de calcul et le sélecteur de profilés — rendus en fragments HTML.

Le site reprend l'écran Streamlit (modules/garde_corps.py) : mêmes champs, mêmes effets de bord à la saisie (le type
pose le système et le remplissage, la catégorie pose q_h), même moteur. Rien n'est recalculé ici : les taux, les
formules et les dessins viennent du moteur ; ce fichier les MET EN FORME.

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 11/11/2026) :
- à gauche, la ligne du garde-corps ouvert (son nom, la liste, copier, supprimer) et six rubriques en accordéon
  (les aides au survol de ⓘ) ; la dernière, « Hypothèses », est secondaire ;
- au centre, les vues du moteur, chacune sous son en-tête technique ;
- à droite, la tête, le verdict, puis deux blocs — « Profilés » (les pièces qui se choisissent) et « Fixation » — ;
  chaque vérification tient en deux lignes : ce qu'elle compare, en clair, puis sa jauge ; elle ouvre son calcul.
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence

from acier.garde_corps import bibliotheque as BI
from acier.garde_corps import charges as CH
from acier.garde_corps import etat as ET
from acier.garde_corps import fixation as FX
from acier.garde_corps import formules as FO
from acier.garde_corps import geometrie as GE
from acier.garde_corps import membres as ME
from acier.garde_corps import schemas as SC
from acier.profiles.designation import ecrite         # (lot DH, étape 4, P9 — K4.7) les désignations écrites ; les clés restent brutes
from acier.garde_corps import types as TY

from . import commun as C
from . import fleche as FL
from . import etabli_compact as E
from . import note_cas as NC

MODULE = "garde_corps"
PAGE = "garde-corps"
MODES = {ME.ELS: "ELS", ME.EUROCODE: "Eurocode"}
FIXATIONS_COURTES = {"platine": "Platine", "laterale": "Latérale", "soudee": "Soudé", "scellee": "Scellé"}
JONCTIONS = {"angle": "Angle", "partielle": "Partielle", "pleine": "Pleine"}
VUES_COURTES = {"elevation": "Élévation", "coupe": "Coupe A-A", "plan": "Plan", "platine": "Platine", "pied": "Fixation", "section": "Section"}
# les familles proposées par défaut dans le sélecteur de chaque rôle (celles de l'écran Streamlit)
FAMILLES = {"montant": ("RHS", "SHS", "CHS"), "lisse": ("RHS", "SHS", "CHS"), "barreau": ("PLAT", "ROND"), "lisse_inter": ("RHS", "SHS", "CHS"),
            "console": ("PLAT",)}
FAMILLES_DEFAUT = {"montant": ("RHS",), "lisse": ("RHS",), "barreau": ("PLAT", "ROND"), "lisse_inter": ("RHS",), "console": ("PLAT",)}
LIB_FAMILLES = {"RHS": "RHS", "SHS": "SHS", "CHS": "CHS", "PLAT": "Plats", "ROND": "Ronds"}
GARDE_CORPS = E.Genre("Garde-corps", "le garde-corps", "ce garde-corps", "un garde-corps")
# les deux blocs du résultat : les pièces dont la section se choisit (ET.ROLES), puis la fixation
BLOCS = ("Profilés", "Fixation")
CLASSES_BLOC = {"p": "ok", "f": "warn", "r": "nok", "v": "warn"}
CALCULS = {"montant": "montant", "lisse": "lisse", "barreau": "barreau", "lisse_inter": "barreau", "console": "console", "soudure": "soudure",
           "ancrage": "platine", "platine": "platine"}


# ------------------------------------------------------------------ l'état
NOM_DEFAUT = "G1"               # comme C1, F1, P1 : un nom court, qui tient entier dans la ligne de l'élément (tablettes)


def nouvel_etat() -> Dict:
    etat = ET.nouvel_etat()
    etat["cas"][0]["nom"] = NOM_DEFAUT
    return etat


def _nom_libre(cas: List[Dict]) -> str:
    """Le premier nom « G<n> » que la note ne porte pas encore."""
    pris = {c.get("nom") for c in cas}
    k = len(cas) + 1
    while f"G{k}" in pris:
        k += 1
    return f"G{k}"


def normaliser(etat: Dict) -> Dict:
    """L'état reçu de l'écran (ou d'un fichier .stab) relu par le moteur : clés manquantes complétées, cas actif valide."""
    return ET.depuis_json(ET.vers_json(etat))


def _cas(etat: Dict) -> Dict:
    return ET.cas_actif(etat)


def _aller(d, chemin: Sequence):
    for c in chemin[:-1]:
        d = d[int(c)] if isinstance(d, list) else d[c]
    k = chemin[-1]
    return d, (int(k) if isinstance(d, list) else k)


# les champs ENTIERS (la table du moteur, qui refuse une décimale en les nommant) ; les autres nombres sont des réels
ENTIERS = frozenset(ET.ENTIERS_BORNES)
# le plus petit entraxe saisi qu'on accepte (mm) : en dessous, c'est une virgule décimale ou des mètres (GC-11)
ENTRAXE_MIN = 100.0
# les champs qu'on peut VIDER : le moteur prend leur valeur par défaut et le dit (la hauteur : 1 100 mm)
VIDE_ADMIS = {("geometrie", "H")}
# le texte indicatif du champ H vidé (C.num(..., auto=…) : le champ part en texte et accepte d'être vidé dans la page)
H_VIDE = f"{GE.H_DEFAUT:,.0f} par défaut".replace(",", C.FINE)


# (lot DH, étape 4, P9 — décision du bureau du 19/12/2026, D11) LE CHAMP « Entraxes imposés » s'écrit à la française,
# comme le champ « Parts C.1 » du plancher : « ; » entre deux entraxes, « , » virgule décimale (« 905 ; 905,5 ») — avant,
# « 905 905.5 », au point. Il se LIT dans les deux écritures, l'ancienne comprise (des espaces entre les entraxes, la
# virgule suivie d'une espace, le point décimal) ; une virgule entre deux chiffres est décimale (« 1200,5 » : 1 200,5 mm,
# jamais 1 200 et 5). La seule écriture ambiguë — sans « ; », une virgule suivie de trois chiffres ou plus (« 1200,900 » :
# 1 200,9 mm, ou 1 200 et 900 comme l'ancien écran la lisait) — est REFUSÉE, avec la règle : jamais lue en silence. Un état
# enregistré garde ses entraxes en nombres : il s'ouvre et calcule à l'identique (tests/test_garde_corps_ecritures.py).
_VIRGULE_AMBIGUE = re.compile(r"\d,\d{3}")


def lire_entraxes(valeur) -> List[float]:
    """Les entraxes saisis (mm), lus dans les deux écritures (ci-dessus) ; ValueError avec le message du refus."""
    s = str(valeur or "").strip()
    if ";" in s:
        mots = [m for morceau in s.split(";") for m in morceau.split()]
    else:
        if _VIRGULE_AMBIGUE.search(s):
            raise ValueError(f"Entraxes ambigus : « {valeur} » — séparez les entraxes par « ; » (« 1200 ; 900 ») ; la virgule est "
                             "la virgule décimale (« 1200,5 »)")
        mots = re.sub(r",(?=\s|$)", " ", s).split()      # (l'ancienne écriture : « 1200, 900 »)
    vals = []
    for mot in mots:
        x = C.lire_nombre(mot)
        if x is None or x <= 0:
            raise ValueError(f"Entraxes illisibles : « {valeur} »")
        if x < ENTRAXE_MIN:
            # (audit du 28/11/2026, GC-11) « 1,2 ; 1,5 » (des mètres) donnait des travées de 1 mm, sans un mot — et des
            # longueurs tributaires fausses
            raise ValueError(f"Entraxes illisibles : « {valeur} » — une travée de {C.saisie(x)} mm, moins de {C.fr(ENTRAXE_MIN, 0)} mm : "
                             "les entraxes se saisissent en mm, séparés par « ; »")
        vals.append(x)
    return vals


def texte_entraxes(entraxes) -> str:
    """Le texte du champ : « 905 ; 905,5 » — chaque entraxe tel que l'état le garde (``commun.nb`` : sans milliers, jusqu'à
    six décimales, jamais moins que la valeur gardée)."""
    return " ; ".join(C.nb(e, 6) for e in (entraxes or []))


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans le cas actif, avec les mêmes effets de bord que l'écran Streamlit. Rend un message si la
    saisie est refusée (nombre illisible), None sinon. ``chemin`` : la liste des clés (« geometrie », « H »)."""
    cas = _cas(etat)
    chemin = [int(c) if isinstance(c, str) and c.isdigit() else c for c in chemin]
    if chemin == ["type"]:
        TY.appliquer_type(cas, valeur)
        return None
    if chemin == ["charges", "mode_P"]:
        cas["charges"]["mode"] = "P" if valeur else "q"
        return None
    if chemin == ["charges", "poser_Q"]:
        # (second audit, 23/12/2026) le bouton de l'avertissement « charge ponctuelle en tête non prise » : la valeur de la norme pour
        # la catégorie saisie, en cas séparé de q_h
        cas["charges"]["Q"], cas["methode"]["comb"] = CH.q_tete(cas["charges"]), "max"
        return None
    if chemin[-1] == "entraxes":
        d, k = _aller(cas, chemin)
        try:
            vals = lire_entraxes(valeur)
        except ValueError as e:
            return str(e)
        d[k] = vals
        return None
    d, k = _aller(cas, chemin)
    ancien = d.get(k) if isinstance(d, dict) else d[k]
    if tuple(chemin) in VIDE_ADMIS:
        # champ « vide = défaut » (C.num(..., auto=…), lu par C.lire_auto) : vidé, None — le moteur prend la valeur par
        # défaut et le dit (brief v12 § 19.1 point 8) ; un nombre, ce nombre ; tout autre texte, refusé comme les autres
        # champs du module, l'état intact (le texte indicatif du champ dit déjà « 1 100 par défaut »)
        try:
            d[k] = C.lire_auto(valeur)
        except ValueError:
            return f"Nombre illisible : « {valeur} »"
        return None
    if isinstance(valeur, bool) or isinstance(ancien, bool):
        d[k] = bool(valeur)
    elif isinstance(ancien, (int, float)) or tuple(chemin) in ENTIERS:
        x = C.lire_nombre(valeur)
        if x is None:
            return f"Nombre illisible : « {valeur} »"
        x = int(x) if tuple(chemin) in ENTIERS and x == int(x) else x
        # (audit du 28/11/2026, GC-E07, GC-E13, GC-E14) une valeur hors de son domaine est refusée par son nom, l'état intact —
        # la règle du MOTEUR (etat.controle_saisie), la même qu'au calcul d'un fichier
        refus = ET.controle_saisie(cas, chemin, x)
        if refus:
            return refus
        d[k] = x
    else:
        d[k] = valeur
    if chemin == ["charges", "categorie"]:
        cas["charges"].update(CH.normaliser(cas["charges"]))
    if chemin == ["methode", "fleche_mode"] and valeur != ancien:
        # (GC-E15) au changement de mode, la flèche admise du MONTANT ne change pas : x (L/x) devient L/x en mm, et inversement
        # — avant, la valeur 100 (pensée L/100) restait, et donnait 100 mm admissibles ; L : la longueur que le moteur emploie
        m = cas["methode"]
        avant = {**cas, "methode": {**m, "fleche_mode": ancien}}
        v = float(m.get("fleche_val") or ME.FLECHE_X_DEFAUT)
        if v > 0:
            # (relecture du 24/12/2026) l'aller-retour rend la valeur quittée — L/100 au mur, 1 mm, puis L/1 800 — tant que la valeur
            # en place est encore sa conversion : ni retouchée, ni les longueurs changées
            q = m.get("fleche_quittee") or {}
            rendue = q.get("mode") == valeur and fleche_derivee(longueur_fleche(avant, ancien), q["val"], ancien) == v
            m["fleche_val"] = q["val"] if rendue else fleche_derivee(longueur_fleche(avant, valeur), v, valeur)
            m["fleche_quittee"] = {"mode": ancien, "val": v}
    return None


def longueur_fleche(cas: Dict, vers: str) -> float:
    """La longueur à laquelle la flèche admise se convertit au changement de mode : celle que le MOTEUR emploie pour sa limite, lue dans
    son résultat, même quand il refuse le calcul (second audit, 23/12/2026 : H partout, et la flèche admise grandissait en latéral et
    au mur) — le montant (H + d_h en latéral). SANS montant, une valeur en mm vaut pour deux pièces, la main courante (son plus grand
    entraxe) et la console (e) au mur ou le barreau de mur à mur : la plus courte vers « mm », la plus longue vers « longueur / x » —
    aucune des deux limites ne grandit."""
    r = ET.verifier(cas)
    g, rp = r["geometrie"], r["remplissage"]
    H = g["H"] if g["H"] > 0 else GE.H_DEFAUT
    if g["systeme"] != "mur" and not g["sans_montant"]:
        return H + g["d_h"]
    s = g["s_max"] or max(float(t.get("s_max") or 0.0) for t in GE.troncons_actifs(cas["geometrie"]))
    if not g["sans_montant"]:
        autre = float(cas["fixation"]["console"].get("e") or 0.0)
    else:
        autre = (rp.get("L") or ET.portee_barreaux(H, cas["remplissage"], {}, None)) if rp["type"] == "barreaux" else s
    return (min if vers == "mm" else max)(s or H, autre or s or H)


def fleche_derivee(L: float, v: float, mode: str) -> float:
    """La valeur de la flèche admissible dans l'autre mode, DU CÔTÉ SÛR (lot DH, étape 4, P9 — décision du bureau du
    19/12/2026) : jamais une flèche admise plus grande qu'avant le changement. Vers « mm » : L/x arrondi VERS LE BAS au
    dixième de mm (L = 1 100, x = 300 : 3,6 mm, et non 3,7 — l'arrondi au plus proche admettait 0,03 mm de trop ; sous 1 mm,
    une console au mur, au centième, puis au millième) ; vers
    « L/x » : L/f arrondi VERS LE HAUT à l'entier (f = 3,7 mm : x = 298, L/298 = 3,69 mm ≤ 3,7, et non 297 — 3,70 > 3,7).
    La comparaison se fait sur les flottants écrits, après coup : l'arrondi ne peut pas repasser au-dessus."""
    r = L / v
    if mode == "mm":
        pas = 10.0 if r >= 1.0 else 100.0 if r >= 0.1 else 1000.0
        f = math.floor(r * pas) / pas
        while f > r:                                  # (un pas de trop par l'arrondi binaire de r × pas)
            f = (round(f * pas) - 1) / pas
        return f
    x = float(math.ceil(r))
    while L / x > v:                                  # (L/x reste ≤ la flèche admise d'avant)
        x += 1.0
    return x


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """Retient une section standard pour un rôle (le clic dans le sélecteur)."""
    ET.appliquer_section(_cas(etat), BI.section({"nom": nom}), role)


def _indice(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les garde-corps de la note : en ouvrir un, en ajouter, en copier un (``index`` ; sans : l'ouvert — la copie
    s'insère juste après), en supprimer un (jamais le dernier)."""
    cas = etat["cas"]
    if action == "activer":
        etat["actif"] = min(max(0, _indice(index)), len(cas) - 1)
    elif action == "ajouter":
        cas.append(ET.nouveau_cas(_nom_libre(cas)))
        etat["actif"] = len(cas) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else min(max(0, _indice(index)), len(cas) - 1)
        c = copy.deepcopy(cas[i])
        c["nom"] = f"{c.get('nom') or 'Garde-corps'} (copie)"
        cas.insert(i + 1, c)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(cas) > 1:
        i = min(max(0, _indice(index)), len(cas) - 1)
        del cas[i]
        if etat["actif"] > i or etat["actif"] >= len(cas):
            etat["actif"] = max(0, etat["actif"] - 1)


def _taux(r: Dict) -> Optional[float]:
    return r["taux_max"] if r.get("statut") != ET.REFUS and r.get("gouvernant") else None


def _niveau(r: Dict, taux: Optional[float]) -> str:
    """Le niveau d'un garde-corps ou d'un bloc de ses résultats : la couleur de son taux ; « v » (À vérifier) quand le moteur nomme ce
    qui empêche de conclure (``a_verifier`` : jamais « Conforme » tout court), sauf non conforme."""
    niv = C.niveau(taux)
    return "v" if niv != "r" and r.get("a_verifier") else niv


def _niveau_cas(r: Dict) -> str:
    """Le niveau d'un garde-corps : « x » sans taux (calcul impossible) ; sinon la couleur de son taux — « v » quand le moteur nomme ce
    qui empêche de conclure —, jamais meilleure que l'état que le moteur lui donne : une règle violée le rend non conforme sous 100 %."""
    t = _taux(r)
    return "x" if t is None else C.pire_niveau((_niveau(r, t), C.NIVEAUX.get(r["statut"], "p")))


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE (l'accueil, la liste des notes) : son élément le plus chargé, tous garde-corps confondus ; une note
    conforme dont un garde-corps reste à vérifier est « À vérifier »."""
    vals = [(t, i) for i, r in enumerate(resultats) if (t := _taux(r)) is not None]
    if not vals:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    t, i = max(vals)
    niv = C.pire_niveau(map(_niveau_cas, resultats))
    nom = etat["cas"][i].get("nom") or f"G{i + 1}"
    if len(vals) < len(resultats):
        # (audit du 28/11/2026, GC-E17) un garde-corps « Calcul impossible » : la note ne se résume pas « Conforme » — le
        # moins bon passe d'abord, comme le statut de la note (``resultat``) et la poutre (api_web/poutre.resume_note)
        j = next(k for k, r in enumerate(resultats) if _taux(r) is None)
        return {"taux": C.pct(t), "niveau": "x", "statut": C.STATUTS["x"][1], "gouvernant": f"{etat['cas'][j].get('nom') or f'G{j + 1}'} · calcul impossible"}
    return {"taux": C.pct(t), "niveau": niv, "statut": C.STATUTS[niv][1], "gouvernant": f"{nom} · {resultats[i]['gouvernant']['libelle']}"}


def elements(etat: Dict, resultats: Optional[List[Dict]] = None) -> str:
    """Rien : les garde-corps de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


# ------------------------------------------------------------------ la saisie
def _noms_sections(groupes: Sequence[str]) -> List[str]:
    return [s["nom"] for s in BI.standards().values() if BI.groupe_de(s) in groupes]


def _h_tete(h) -> str:
    """H dans l'en-tête de la rubrique : la valeur saisie (« 1300 »), ou, champ vidé, la valeur par défaut que le moteur
    prend, dite comme telle (« 1100 (défaut) ») — jamais « H » sans valeur."""
    return C.nb(h) if h is not None else f"{C.nb(GE.H_DEFAUT)} (défaut)"


def formulaire(etat: Dict, res: Optional[Dict] = None) -> str:
    """Les six rubriques du garde-corps ouvert : 1 Garde-corps, 2 Tronçons, 3 Remplissage, 4 Charges, 5 Fixation,
    6 Hypothèses (secondaire). Chaque champ est lié à un chemin de l'état ; les aides sont au survol de ⓘ. Deux champs
    par ligne seulement là où ils tiennent (libellés très courts, petites valeurs) : la colonne fait 340 px, et une
    valeur doit s'y lire en entier (« 3 600 mm »)."""
    cas = _cas(etat)
    res = res if res is not None else ET.verifier(cas)
    g, ch, rp, fx, m = cas["geometrie"], cas["charges"], cas["remplissage"], cas["fixation"], cas["methode"]
    L, L2 = C.ligne, C.ligne2
    geo = res.get("geometrie") or {}
    # 1 · le garde-corps (son nom se modifie sur sa ligne, en tête de la colonne)
    s1 = (L("Type", C.choix(["type"], cas.get("type"), [(k, v["libelle"]) for k, v in TY.TYPES.items()]), aide=TY.TYPES[TY.type_de(cas)]["description"],
            full=True)
          + L("Forme", C.segments(["geometrie", "forme"], g.get("forme"), [(k, v[:1].upper() + v[1:]) for k, v in GE.FORMES.items()]), full=True)
          + L("hauteur", C.num(["geometrie", "H"], g.get("H"), "mm", auto=H_VIDE), "H", _aide_H(cas))
          + L("pente", C.num(["geometrie", "pente"], g.get("pente"), "°", mini=0, maxi=60), "α", "Garde-corps d'escalier ; 0 : horizontal."))
    # 2 · les tronçons
    n = GE.N_TRONCONS.get(g.get("forme", "droit"), 1)
    s2 = ""
    for i in range(n):
        tr = g["troncons"][i]
        s2 += ((f'<div class="grp">Tronçon {i + 1}</div>' if n > 1 else "")
               + L("longueur", C.num(["geometrie", "troncons", i, "L"], tr.get("L"), "mm"), "L")
               + L("entraxe maxi", C.num(["geometrie", "troncons", i, "s_max"], tr.get("s_max"), "mm"), "s",
                   "La longueur est répartie en travées égales ne dépassant pas cet entraxe, sauf si des entraxes sont saisis.")
               + L("Entraxes imposés", C.texte(["geometrie", "troncons", i, "entraxes"], texte_entraxes(tr.get("entraxes")),
                                                "réguliers"), full=True))
    s2 += (L("Début", C.choix(["geometrie", "debut"], g.get("debut"), list(GE.EXTREMITES.items())), full=True)
           + L("Fin", C.choix(["geometrie", "fin"], g.get("fin"), list(GE.EXTREMITES.items())), full=True)
           # (audit du 28/11/2026, GC-E11) le modèle de la main courante, celui de l'écran Streamlit : un fichier « continue »
           # se calculait continu sur le site sans qu'on le voie, et sans retour possible à deux appuis
           + L("Main courante", C.segments(["lisse", "appuis"], cas["lisse"].get("appuis", "deux"), [("deux", "2 appuis"), ("continue", "Continue")]), full=True,
               aide="Continue : la charge sur les travées les plus défavorables d'un tronçon ; les montants intérieurs reçoivent la réaction de la poutre "
                    "continue. Travées inégales : la main courante elle-même reste sur deux appuis."))
    if geo.get("sans_montant"):
        s2 += C.aide("Sans montant : la main courante porte de mur à mur (les deux bouts ancrés, une seule travée).")
    # 3 · le remplissage
    rpt = rp.get("type")
    if rpt == "barreaux":
        basses = _noms_sections(["creux", "froid", "plats", "ronds"])
        cur = (rp.get("section_basse") or {}).get("nom")
        s3 = (L("entraxe des barreaux", C.num(["remplissage", "entraxe"], rp.get("entraxe"), "mm"), "e<sub>b</sub>")
              + L("lisse basse", C.num(["remplissage", "h_bas"], rp.get("h_bas"), "mm"), "h<sub>bas</sub>", "Axe de la lisse basse au-dessus de la platine.")
              + L("Lisse basse", C.choix(["remplissage", "section_basse", "nom"], cur, [(x, ecrite(x)) for x in ([cur] if cur not in basses else []) + basses]),
                  full=True, aide="Elle fixe la portée des barreaux ; elle n'est pas vérifiée. La section des barreaux se choisit dans le résultat."))
        r = res.get("remplissage") or {}
        resume3 = f"barreaux · e {C.nb(rp.get('entraxe'))} mm" + (f" · portée {C.saisie(r['L'])} mm" if r.get("L") else "")
    elif rpt == "lisses":
        s3 = (L("nombre de lisses", C.num(["remplissage", "n_lisses"], rp.get("n_lisses"), "", entier=True, mini=1), "n")
              + L("entraxe des lisses", C.num(["remplissage", "entraxe_lisses"], rp.get("entraxe_lisses"), "mm"), "e<sub>l</sub>"))
        resume3 = f"{rp.get('n_lisses')} lisses · e {C.nb(rp.get('entraxe_lisses'))} mm"
    elif rpt == "panneau":
        s3 = (L("lisse basse", C.num(["remplissage", "h_bas"], rp.get("h_bas"), "mm"), "h<sub>bas</sub>")
              + C.aide("La résistance du panneau sous q<sub>r</sub> et Q<sub>r</sub> est à justifier par le fournisseur ; la note le dit. " + TY.CABLES))
        resume3 = "panneau"
    else:
        s3 = C.aide("Main courante seule, sans remplissage (rampe, lisse de protection).")
        resume3 = "aucun"
    # 4 · les charges
    cats = [(c[0], c[1] + (f" — {C.nb(c[2])} kN/m" if c[2] is not None else "")) for c in CH.CATEGORIES]
    s4 = (L("Catégorie", C.choix(["charges", "categorie"], ch.get("categorie"), cats), full=True)
          + '<div class="grp">Sur la main courante</div>'
          + L("horizontale", C.num(["charges", "qh"], ch.get("qh"), "kN/m", desactive=ch.get("categorie") != "perso"), "q<sub>h</sub>", CH.SOURCE_QH)
          + L("verticale", C.num(["charges", "qv"], ch.get("qv"), "kN/m"), "q<sub>v</sub>", CH.SOURCE_QV)
          + '<div class="grp">Sur le remplissage</div>'
          + L("ponctuelle", C.num(["charges", "Qr"], ch.get("Qr"), "kN"), "Q<sub>r</sub>", CH.SOURCE_QR_PONCT)
          + L("pression", C.num(["charges", "qr"], ch.get("qr"), "kN/m²"), "q<sub>r</sub>", CH.SOURCE_QR)
          + C.case(["charges", "cumul"], bool(ch.get("cumul")), "Cumuler q<sub>h</sub> et q<sub>v</sub> (cas 1 + 2, côté sûr)")
          + C.case(["charges", "mode_P"], ch.get("mode") == "P", "Saisir directement la charge P par montant"))
    if ch.get("mode") == "P":
        s4 += L("par montant", C.num(["charges", "P"], ch.get("P"), "kN"), "P")
    s4 += L("ponctuelle en tête", C.num(["charges", "Q"], ch.get("Q"), "kN"), "Q",
            f"{CH.SOURCE_Q[:1].upper()}{CH.SOURCE_Q[1:]} ; 0 : non prise. Elle charge la main courante et, posée au droit d'un appui, le montant (ou la console, ou le mur) "
            "et sa fixation.")
    if (ch.get("Q") or 0) > 0:
        # (GC-E11) la combinaison de Q avec q_h, celle de l'écran Streamlit
        s4 += L("Q et q<sub>h</sub>", C.segments(["methode", "comb"], m.get("comb", "somme"), [("somme", "Ensemble"), ("max", "Séparées")]), full=True,
                aide="Ensemble : Q s'ajoute à q_h ; séparées : Q seule est un cas à part.")
    s4 += C.aide("Quatre cas distincts : <b>chaque charge agit seule</b>, sauf cumul demandé.")
    # 5 · la fixation
    typ = fx.get("type")
    s5 = L("Fixation", C.segments(["fixation", "type"], typ, list(FIXATIONS_COURTES.items())), full=True)
    if g.get("systeme") == "mur":
        s5 += L("console : mur → axe", C.num(["fixation", "console", "e"], fx["console"].get("e"), "mm"), "e")
    if geo.get("sans_montant"):
        s5 += C.aide("Sans montant : rien à fixer, la main courante est ancrée dans les murs.")
    elif typ == "scellee":
        s5 += C.aide(ET.piece_fixee("Montant scellé : la fixation n'est pas vérifiée ici.", g.get("systeme")))
    else:
        lat = typ == FX.LATERALE and g.get("systeme") == "montants"
        sd = fx["soudure"]
        s5 += '<div class="grp">Soudure</div>' + L("Jonction", C.segments(["fixation", "soudure", "jonction"], sd.get("jonction"), list(JONCTIONS.items())), full=True)
        tp = ("platine t<sub>p</sub>", C.num(["fixation", "platine", "tp"], fx["platine"].get("tp"), "mm"), "Épaisseur de la platine.")
        if sd.get("jonction") == "angle":
            s5 += L2(("gorge a", C.num(["fixation", "soudure", "a"], sd.get("a"), "mm"), ""), tp)
        elif sd.get("jonction") == "partielle":
            s5 += (L("pénétration", C.num(["fixation", "soudure", "p"], sd.get("p"), "mm"), "p")
                   + L("renfort", C.num(["fixation", "soudure", "renfort"], sd.get("renfort"), "mm"), "a<sub>r</sub>", "0 : sans renfort.")
                   + L("épaisseur de platine", C.num(["fixation", "platine", "tp"], fx["platine"].get("tp"), "mm"), "t<sub>p</sub>"))
        else:
            s5 += L("épaisseur de platine", C.num(["fixation", "platine", "tp"], fx["platine"].get("tp"), "mm"), "t<sub>p</sub>")
        if typ in ("platine", FX.LATERALE):
            pl, an = fx["platine"], fx["ancrage"]
            s5 += '<div class="grp">Platine et ancrage</div>'
            if lat:
                s5 += L("descente", C.num(["fixation", "platine", "d_h"], pl.get("d_h"), "mm"), "d<sub>h</sub>", "Du dessus de dalle au haut de la platine.")
            s5 += (L2((("hauteur" if lat else "côté") + " b<sub>p</sub>", C.num(["fixation", "platine", "bp"], pl.get("bp"), "mm"),
                       "Hauteur de la platine." if lat else "Dimension de la platine dans le sens de l'effort."),
                      ("largeur l<sub>p</sub>", C.num(["fixation", "platine", "lp"], pl.get("lp"), "mm"), ""))
                   + L("entraxe des rangées", C.num(["fixation", "ancrage", "ex"], an.get("ex"), "mm"), "e<sub>x</sub>")
                   + L("par rangée", C.num(["fixation", "ancrage", "n_par_rangee"], an.get("n_par_rangee"), "", entier=True, mini=1, maxi=4), "n")
                   + L("entraxe dans la rangée", C.num(["fixation", "ancrage", "ey"], an.get("ey"), "mm"), "e<sub>y</sub>")
                   + L("Ancrage", C.segments(["fixation", "ancrage", "type"], an.get("type"), [("cheville", "Chevilles"), ("boulon", "Boulons")]), full=True))
            if an.get("type") == "boulon":
                s5 += L2(("boulon", C.choix(["fixation", "ancrage", "boulon"], an.get("boulon"), [(b, b) for b in FX.boulons()]), ""),
                         ("classe", C.choix(["fixation", "ancrage", "classe"], an.get("classe"), [(c, c) for c in FX.classes()]), ""))
            else:
                # (audit du 23/12/2026, CORN-14) le trou de la platine vient du diamètre écrit dans le nom : il se lit à côté
                s5 += (L(f"Cheville, {FX.texte_trou(an)}", C.texte(["fixation", "ancrage", "nom"], an.get("nom"), "désignation"), full=True)
                       + L("traction, par cheville", C.num(["fixation", "ancrage", "NRd"], an.get("NRd"), "kN"), "N<sub>Rd</sub>",
                           "Valeur de calcul en traction de l'ETA, pour le béton et la profondeur du projet.")
                       + L("cisaillement, par cheville", C.num(["fixation", "ancrage", "VRd"], an.get("VRd"), "kN"), "V<sub>Rd</sub>"))
    # 6 · les hypothèses (secondaire : la méthode et ses coefficients)
    s6 = (L("Méthode", C.segments(["methode", "mode"], m.get("mode"), list(MODES.items())), full=True)
          + L("Nuance", C.choix(["methode", "nuance"], m.get("nuance"), [(k, k) for k in ET.nuances()]), full=True)
          + L("module d'élasticité", C.num(["methode", "E"], m.get("E"), "N/mm²"), "E")
          + L("Flèche", C.segments(["methode", "fleche_mode"], m.get("fleche_mode"), [("L/x", "longueur / x"), ("mm", "en mm")]), full=True)
          + L("x, ou la valeur en mm", C.num(["methode", "fleche_val"], m.get("fleche_val"), ""), "",
              f"x = {C.nb(ME.FLECHE_X_DEFAUT)} par défaut : {FL.limite(ME.FLECHE_X_DEFAUT, lettre='H')} pour un montant, "
              f"{FL.limite(ME.FLECHE_X_DEFAUT, lettre='e')} pour une console au mur, {FL.limite(ME.FLECHE_X_DEFAUT)} pour une lisse ou un barreau. "
              "En mm : la même valeur pour toutes les pièces."))
    # (relecture du 24/12/2026) sans montant, la conversion en mm suit la pièce la plus courte (``longueur_fleche``) : dit sous le champ
    courte = "la console" if g.get("systeme") == "mur" and not geo.get("sans_montant") else "les barreaux" if geo.get("sans_montant") and rpt == "barreaux" else ""
    if courte and m.get("fleche_mode") == "mm":
        s6 += C.aide(f"Une seule limite pour {courte} et la main courante : la conversion en mm garde la plus stricte des deux.")
    if m.get("mode") == ME.ELS:
        s6 += (L("σ<sub>adm</sub> = f<sub>y</sub> /", C.num(["methode", "gamma_adm"], m.get("gamma_adm"), ""), "γ<sub>adm</sub>",
                 "σ_adm = f_y/1,5 (156,7 N/mm² en S235), τ_adm = σ_adm/√3, σ_eq = √(σ² + 3τ²) ≤ σ_adm.")
               + L("cordons", C.num(["methode", "k"], m.get("k"), "kg/(mm·cm)"), "k")
               + L("résistances de calcul → service", C.num(["methode", "gamma_F"], m.get("gamma_F"), ""), "γ<sub>F</sub>"))
    else:
        s6 += (L2(("γ<sub>Q</sub>", C.num(["methode", "gamma_Q"], m.get("gamma_Q"), ""), "Coefficient des charges."),
                  ("γ<sub>M0</sub>", C.num(["methode", "gamma_M0"], m.get("gamma_M0"), ""), "Coefficient des sections."))
               + L("boulons, cordons", C.num(["methode", "gamma_M2"], m.get("gamma_M2"), ""), "γ<sub>M2</sub>")
               + L("Critère des cordons", C.choix(["methode", "ec"], m.get("ec"), [("directionnelle", "directionnelle"), ("simplifiee", "simplifiée")]),
                   full=True))
    trs = GE.longueurs_troncons(g)
    # (lot DH, étape 4, P9 — reliquat 18) les longueurs saisies en mm, écrites en m par LA règle des mètres (``commun.metres``)
    resume2 = f"{C.metres(sum(trs) / 1000)} m · {geo.get('phrase', '')}" if trs else ""
    # H en tête du résumé (intégration du lot B) : la colonne du PC (340 px) coupe le résumé par des points de suspension ;
    # « H 1100 (défaut) » doit se lire entier, le type se relit dans la rubrique ouverte
    return (C.section(1, "Garde-corps", f"H {_h_tete(g.get('H'))} · {TY.libelle(cas)}", s1, True, "gc")
            + C.section(2, "Tronçons", resume2, s2, False, "tr")
            + C.section(3, "Remplissage", resume3, s3, False, "rp")
            + C.section(4, "Charges", _resume_charges(ch), s4, False, "ch")
            + C.section(5, "Fixation", FIXATIONS_COURTES.get(typ, ""), s5, False, "fx")
            + C.section(6, "Hypothèses", f"{MODES.get(m.get('mode'))} · {m.get('nuance')} · flèche {_fleche_txt(m, g.get('systeme', 'montants'), bool(geo.get('sans_montant')), court=True, laterale=bool(geo.get('laterale')))}", s6, False, "me",
                        secondaire=True))


def _fleche_txt(m: Dict, systeme: str = "montants", sans_montant: bool = False, court: bool = False, laterale: bool = False) -> str:
    """La limite de flèche selon son mode — UNE fonction pour le résumé de la rubrique et les hypothèses (audit du
    28/11/2026, GC-E15 : le résumé disait « L/20 » pour 20 mm admissibles). (lot DH, étape 4, P9 — K6.2, décision du bureau
    du 19/12/2026, Q4 a) La lettre de la longueur de CHAQUE élément, x tel que saisi, par le formateur du site
    (``fleche.limite``) : « H/100 (montants), L/100 (lisses, barreaux) », au mur « e/100 (consoles), … », sans montant
    « L/100 » ; ``court`` (le résumé) : « H/100 · L/100 » ; en mm : « 20 mm »."""
    if m.get("fleche_mode", "L/x") != "L/x":          # (la CLÉ du mode, « L/x » ou « mm » : membres.methode_defaut)
        return f"{C.saisie(m.get('fleche_val'))} mm"
    x = float(m.get("fleche_val") or ME.FLECHE_X_DEFAUT)
    if sans_montant:
        return FL.limite(x)
    # (lot DH, étape 4, Traitement — constat de relecture « écritures » 1) en fixation latérale, le montant est une console de
    # H + d_h (il descend le long du nez de dalle) : « (H + d_h)/100 », H gardant la hauteur du garde-corps
    lettre = "(H + d<sub>h</sub>)" if laterale else "H"
    tete, quoi = (FL.limite(x, lettre="e"), "consoles") if systeme == "mur" else (FL.limite(x, lettre=lettre), "montants")
    return f"{tete} · {FL.limite(x)}" if court else f"{tete} ({quoi}), {FL.limite(x)} (lisses, barreaux)"


def _resume_charges(ch: Dict) -> str:
    """Le résumé de la rubrique Charges : la catégorie et q_h ; en mode P, la charge P par montant, qui gouverne (GC-E20)."""
    if ch.get("mode") == "P":
        return f"P {C.nb(ch.get('P'))} kN par montant"
    return f"{CH.libelle_categorie(ch.get('categorie'))} · q<sub>h</sub> {C.nb(ch.get('qh'))} kN/m"


def _aide_H(cas: Dict) -> str:
    """L'aide du champ H, selon la fixation (GC-E20) : en latéral, H se mesure du dessus de la dalle (le montant descend en
    plus de d_h le long du nez de dalle) ; au mur, du sol ; sinon, du dessus de la platine."""
    fin = " ; la charge s'applique au plus à 1,20 m (EN 1991-1-1 §6.4)."
    if cas["geometrie"].get("systeme") == "mur":
        return "Hauteur de l'axe de la main courante au-dessus du sol (ou du nez des marches)" + fin
    if cas["fixation"].get("type") == FX.LATERALE:
        return "Hauteur de l'axe de la main courante au-dessus du dessus de la dalle (le montant descend en plus de d_h jusqu'au haut de la platine latérale)" + fin
    return "Hauteur de l'axe de la main courante au-dessus de la platine" + fin


def _dims(cas: Dict, res: Dict) -> str:
    """« · Barreaudage vertical · 3,60 m » : ce qu'on lit d'un garde-corps dans la liste de la note (HTML)."""
    lg = (res.get("geometrie") or {}).get("L_total")
    return f"· {C.esc(TY.libelle(cas))}" + (f" · {C.metres(lg / 1000)}{C.NBSP}m" if lg else "")


def arbre(etat: Dict, res: Optional[Dict] = None, resultats: Optional[List[Dict]] = None) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne du
    garde-corps ouvert (son nom, qu'un clic modifie ; la liste des garde-corps de la note ; copier, supprimer), que
    l'écran pose dans l'en-tête du panneau, puis ses six rubriques."""
    resultats = resultats or [ET.verifier(c) for c in etat["cas"]]
    noms = [(c.get("nom") or f"G{i + 1}", _dims(c, r), False) for i, (c, r) in enumerate(zip(etat["cas"], resultats))]
    return E.arbre(GARDE_CORPS, noms, etat["actif"], formulaire(etat, res), "gardecorps", compact=True)


# ------------------------------------------------------------------ le résultat
def _blocs(res: Dict) -> Dict:
    """Les blocs de formules du moteur, par élément ; la soudure (groupe, point, critère) au même format."""
    sd = FO.soudure(res)
    soud = {"cas": "", "autres": "", "groupes": [(t, sd.get(k, [])) for k, t in (("groupe", "Groupe de cordons"), ("point", "Point le plus sollicité"),
                                                                                    ("critere", "Critère"))]}
    soud["subs"] = [x for _, xs in soud["groupes"] for x in xs]
    return {"montant": FO.montant(res), "console": FO.console(res), "lisse": FO.lisse(res), "barreau": FO.barre(res), "platine": FO.platine(res),
            "soudure": soud}


NOMS_TAUX = {"η_eq": "Contrainte équivalente", "η_τ": "Cisaillement", "η_f": "Flèche", "η_σ": "Contrainte", "η_t": "Ancrages · traction",
             "η_v": "Ancrages · cisaillement", "η_inter": "Ancrages · traction et cisaillement", "η_p": "Platine · flexion", "η_ailes": "Platine · ailes",
             "η_LT": "Déversement"}
UNITES = {"σ": "N/mm²", "τ": "N/mm²", "f": "mm", "F": "kN", "N": "kN", "V": "kN", "|": "N/mm"}


def _tableau(cle: str, bloc: Dict) -> List[Dict]:
    """Les lignes du tableau de la fenêtre de calcul : chaque taux η = valeur / limite du moteur, avec ses deux termes."""
    import re
    subs = bloc.get("subs") or [x for _, xs in bloc.get("groupes", []) for x in xs]
    defs = {s.nom: s for s in subs}
    lignes = []
    for s in subs:
        nom = NOMS_TAUX.get(s.nom) or ("Cordons de soudure" if cle == "soudure" and s.nom == "η" else None)
        if not nom or not s.vals:
            continue
        vals = list(s.vals.values())
        if len(vals) < 2:
            continue
        (sv, vv), terme_l = vals[0][:2], vals[1]
        sl, vl = terme_l[:2]
        d = defs.get(sv)
        u = (d.unit if d is not None and d.unit else UNITES.get(sv[0], ""))
        simple = re.fullmatch(r"\w+/\w+", s.template or "") is not None
        if simple:
            formule = FO.morceaux(d)[0][1] if d is not None and len(FO.morceaux(d)[0]) > 1 else ""
            f_html = f"{C.symb_math(sv)} = {C.symb_math(formule)}" if formule else C.symb_math(sv)
            # (lot DH, étape 4, P9 — K4.4/K5.3b, D4 a ; décision du bureau du 19/12/2026) une LIMITE que le moteur écrit
            # telle que tapée (une saisie : son terme porte ses décimales — N_Rd, V_Rd d'une cheville en Eurocode, la flèche
            # admissible en mm) s'écrit comme saisie : « ≤ 9,125 kN », « ≤ 10,25 mm » (avant « 9,1 », « 10,3 » : une limite
            # plus favorable que la saisie) ; la valeur, au dixième ou au centième, prend les décimales qui la départagent
            # de la limite écrite (``commun.ecart`` : jamais « 9,00 > 9,0 »)
            lim_saisie = len(terme_l) > 2
            valeur = f"{C.ecart(vv, vl, 2 if abs(vv) < 10 else 1, 1, 3 if lim_saisie else 1)} {u}".strip()
            limite = f"{C.symb_math(sl)} = {C.saisie(vl, 1, 3) if lim_saisie else C.fr(vl, 1)} {u}".strip()
        else:
            f_html = f"{C.symb_math(s.nom)} = {C.symb_math(FO.morceaux(s)[0][1])}"
            valeur, limite = C.fr(s.res, 2), "1,00"
        lignes.append({"nom": nom, "formule": f_html, "valeur": valeur, "limite": limite, "taux": C.pct(s.res, 1), "niveau": C.niveau(s.res), "t": s.res})
    lignes.sort(key=lambda li: -li["t"])
    if lignes:
        lignes[0]["gov"] = True
    return lignes


def _detail(bloc: Dict) -> str:
    out = ""
    for titre, subs in bloc.get("groupes", []):
        lignes = []
        for s in subs:
            parts, r = FO.morceaux(s)
            lignes.append({"parts": parts, "res": r, "niveau": C.niveau(s.res) if s.nom.startswith("η") else ""})
        if lignes:
            out += f'<div class="ck-g"><div class="ck-t">{C.esc(titre)}</div>{C.lignes_fx(lignes)}</div>'
    return out


def _hypotheses(res: Dict) -> List[str]:
    m = res["methode"]
    fy = res["acier"]["fy"]
    geo = res.get("geometrie") or {}
    fl = _fleche_txt(m, geo.get("systeme", "montants"), bool(geo.get("sans_montant")), laterale=bool(geo.get("laterale")))
    if m.get("mode") == ME.ELS:
        lim = ME.limites(m, fy)
        meth = (f"Méthode <b>ELS</b> · σ<sub>adm</sub> = f<sub>y</sub> / {C.nb(lim['coef'])} = {C.fr(lim['sigma'])} N/mm²"
                + C.esc(ET.texte_limite_commune(res["acier"])))
    else:
        meth = f"Méthode <b>Eurocode</b> · γ<sub>Q</sub> = {C.nb(m.get('gamma_Q'))} · γ<sub>M0</sub> = {C.nb(m.get('gamma_M0'))}"
    # la valeur RETENUE pour l'ensemble et d'où elle vient ; chaque fenêtre de calcul dit la f_y de SON élément
    hyp = FX.hypothese_soudure(res.get("fixation"))
    return [f"Acier <b>{C.esc(res['acier']['nuance'])}</b> · f<sub>y</sub> = {C.nb(fy)} N/mm²{C.esc(ET.origine_retenue(res['acier']))}", meth,
            f"Flèche ≤ <b>{fl}</b>"] + ([f"Soudure — {C.esc(hyp)}"] if hyp else [])


def _optimaux(cas: Dict) -> Dict[str, Dict]:
    """Le plus léger qui tient, pour chaque rôle, parmi les familles par défaut (l'étoile des lignes du résultat)."""
    out = {}
    for role in ET.roles_du_cas(cas):
        cands = [c for c in ET.candidats(cas, role, None, 15.0) if c["section"]["famille"].replace("-F", "") in FAMILLES_DEFAUT.get(role, ())]
        cands.sort(key=lambda c: c["masse"])
        b = ET.plus_leger(cands)
        if b is not None:
            out[role] = {"nom": b["section"]["nom"], "taux": C.pct(b["taux"]), "retenu": b["section"]["nom"] == (ET.spec_du_role(cas, role) or {}).get("nom")}
    return out


# le critère d'une ligne du résultat, en court (le tableau de la fenêtre de calcul garde le nom entier)
CRITERES_COURTS = {"Contrainte équivalente": "σ<sub>éq</sub>", "Cisaillement": "τ", "Flèche": "Flèche", "Contrainte": "σ",
                   "Ancrages · traction": "Traction", "Ancrages · cisaillement": "Cisaillement",
                   "Ancrages · traction et cisaillement": "Traction et cisaillement", "Platine · flexion": "Flexion", "Platine · ailes": "Ailes",
                   "Cordons de soudure": "Cordons", "Déversement": "Déversement"}
TITRES_CALCUL = {"montant": "Montant principal", "lisse": "Main courante", "barreau": "Remplissage", "console": "Console",
                 "platine": "Fixation · platine et ancrages", "soudure": "Soudure du montant sur la platine"}


def _lignes_calcul(e: Dict, blocs: Dict) -> List[Dict]:
    """Les lignes du tableau de calcul qui concernent un élément du résultat, la plus chargée d'abord : celles de sa
    fenêtre — l'ancrage et la platine partagent la même, chacun y a les siennes."""
    cal = CALCULS.get(e["cle"], "")
    lignes = _tableau(cal, blocs[cal]) if cal and (blocs.get(cal) or {}).get("groupes") else []
    if e["cle"] == "ancrage":
        lignes = [li for li in lignes if li["nom"].startswith("Ancrages")]
    elif e["cle"] == "platine":
        lignes = [li for li in lignes if li["nom"].startswith("Platine")]
    return lignes


def _comparaison(e: Dict, blocs: Dict) -> str:
    """Ce qu'une vérification compare, en clair (HTML) : le critère qui gouverne l'élément, sa valeur face à sa limite
    — la première ligne du tableau de sa fenêtre de calcul —, puis le cas de charge."""
    lignes = _lignes_calcul(e, blocs)
    d = e.get("detail") if isinstance(e.get("detail"), dict) else {}
    cas_ch = d.get("cas_charge")
    suite = f" · {C.esc(CH.CAS_LIBELLES.get(cas_ch, f'cas {cas_ch}').split(' · ')[0])}" if cas_ch else ""
    if not lignes:
        crit = ME.critere_texte(e["critere"]) if e["cle"] in ET.ROLES else e["critere"]
        return f"{C.esc(crit)}{suite}"
    li = lignes[0]
    # « Flèche 7,01 ≤ 11,0 mm · cas 1 » : le critère en court, la valeur sans son unité (la limite la porte), puis la limite
    valeur = li["valeur"].partition(" ")[0]
    return f'{CRITERES_COURTS.get(li["nom"], C.esc(li["nom"]))} {valeur} {"≤" if li["t"] <= 1 else "&gt;"} {li["limite"].split(" = ")[-1]}{suite}'


def _nom_et_piece(e: Dict) -> tuple:
    """Le nom d'un élément du résultat et sa pièce (la section choisie, la gorge, les ancrages…), tirés de son libellé.
    Le nom est dit COURT (« Montant M2 », « Lisses (2) ») : dans la colonne des résultats, le nom, la section et le taux
    tiennent sur une ligne sans être coupés."""
    parts = e["libelle"].split(" · ")
    nom = parts[0].replace(" principal", "").replace(" intermédiaires", "")
    if e["cle"] == "lisse" and (e.get("detail") or {}).get("appuis") == "continue":
        return nom, (parts[1] if len(parts) > 1 else "") + " · continue"     # (GC-E11) le modèle se lit sur la ligne
    if e["cle"] in ET.ROLES:
        return nom, (parts[1] if len(parts) > 1 else "")
    if nom.startswith("Platine "):
        return "Platine", nom[len("Platine "):]
    return nom, " · ".join(parts[1:]).replace("cordon d'angle ", "gorge ").replace(" chevilles", "")


def _charges_du_calcul(res: Dict) -> List[Dict]:
    """Les charges qui ont un objet : Q_r et q_r (3 et 4) seulement avec un remplissage (barreaux, lisses, panneau) — audit
    du 28/11/2026, GC-16 : une main courante murale ou seule les listait, sans élément qui les reçoive."""
    avec = (res.get("remplissage") or {}).get("type") in ("barreaux", "lisses", "panneau")
    return [c for c in res.get("charges_tableau") or [] if avec or c["n"] not in (3, 4)]


def _charges_txt(res: Dict) -> str:
    """Les charges du calcul, sur une ligne (HTML) : « q_h 0,5 kN/m · q_v 0,5 kN/m · Q_r 0,5 kN · q_r 0,5 kN/m² »."""
    return " · ".join(f"{C.symb_math(c['symbole'])}{C.NBSP}{C.nb(c['valeur'])}{C.NBSP}{c['unite']}" for c in _charges_du_calcul(res))


def _entete(res: Dict, titre: str) -> str:
    """L'en-tête technique d'une vue : le type, l'acier et la méthode ; la géométrie ; les charges (en texte)."""
    m = res["methode"]
    sous = f"{C.esc(res.get('type_libelle', ''))} · {C.esc(res['acier']['nuance'])} · {MODES.get(m.get('mode'), '')}"
    charges = " · ".join(f"{c['symbole'].replace('_', '')} = {C.nb(c['valeur'])} {c['unite']}" for c in _charges_du_calcul(res))
    return E.entete(titre.upper(), sous, [(res.get("geometrie") or {}).get("phrase", ""), charges], None)


def _refusees(res: Dict, saisie: Dict) -> List[tuple]:
    """Les pièces de la fixation que le moteur REFUSE (``etat._conclure_fixation`` : elles n'ont pas de taux) : (leur ligne du bloc,
    leur ligne de « tout le calcul », qui porte le motif). Second audit du 23/12/2026, CROI-09 : la ligne disparaissait, et le bloc
    « Conforme · 55 % » était celui des pièces qui restent."""
    fx = res.get("fixation") or {}
    out = []
    for cle, taux, nom, piece, etat_txt in (
            ("soudure", "taux", "Soudure", FX.texte_soudure(saisie["soudure"]).replace("cordon d'angle ", "gorge "), "non vérifiée"),
            ("platine", "taux_max", "Platine et ancrages", "", "non vérifiés")):
        r = fx.get(cle)
        if r is None or r.get(taux) is not None:
            continue
        motif = " ; ".join(m.removeprefix("Refus : ") for m in r.get("messages", []) if m.startswith("Refus"))
        out.append((C.ligne_verif(nom, "", None, "r", piece=C.esc(piece), etat_txt=etat_txt),
                    {"nom": f"{nom}<span>{C.esc(piece)}</span>", "formule": C.symb_math(motif), "valeur": "—", "limite": "—", "niveau": "r",
                     "etat_txt": "Refus"}))                      # (un mot court : la case du taux est étroite au téléphone)
    return out


def _fenetre_bloc(i: int, cles: Sequence[str], blocs: Dict, hyps: List[str], refusees: Sequence[Dict] = ()) -> str:
    """« Tout le calcul » d'un bloc (fenêtre ``s<i>``) : le tableau de toutes ses vérifications, chacune nommée par sa
    pièce — les pièces refusées (``refusees``), puis la plus chargée — ; puis le détail des formules, pièce par pièce."""
    lignes, detail = [], ""
    for k in dict.fromkeys(cles):
        b = blocs.get(k) or {}
        if not b.get("groupes"):
            continue
        titre = TITRES_CALCUL.get(k, k)
        for li in _tableau(k, b):
            li = dict(li, nom=f"{C.esc(titre)}<span>{li['nom']}</span>")
            li.pop("gov", None)
            lignes.append(li)
        detail += f'<div class="ck-g"><div class="ck-t">{C.esc(titre)}</div></div>{_detail(b)}'
    if not lignes and not refusees:
        return ""
    lignes.sort(key=lambda li: -li["t"])
    if lignes:
        lignes[0]["gov"] = True
    return C.fenetre_calcul(f"s{i}", BLOCS[i], "toutes les vérifications du bloc · les formules de la note", hyps, [*refusees, *lignes], detail)


def _efforts_lies(txt: str) -> str:
    """« N = 0,45 kN » d'un message reste sur une ligne (le symbole, sa valeur et son unité liés par des insécables)."""
    return re.sub(r"\b([NVMH]) = ([\d,]+) (kN)", lambda m: C.NBSP.join((m[1], "=", m[2], m[3])), txt)


def _poser_Q(cas: Dict) -> str:
    """Le bouton de l'avertissement « charge ponctuelle en tête non prise » : il la pose, à la valeur de la norme pour la catégorie."""
    return (f' <button type="button" class="btn sm" data-agir data-chemin="charges/poser_Q" data-valeur="1">'
            f'Poser {C.nb(CH.q_tete(cas["charges"]))}{C.NBSP}kN en cas séparé</button>')


def resultat(etat: Dict, avec_optimaux: bool = True) -> Dict:
    """Le calcul et sa mise en forme : la tête (le nom, le type et la géométrie), le verdict, les deux blocs (« Profilés »,
    « Fixation ») de vérifications sur deux lignes, les messages, la masse ; les fenêtres de calcul (une par pièce, une
    par bloc), les vues sous leur en-tête technique, la colonne de gauche, le résumé de la note."""
    cas = _cas(etat)
    res = ET.verifier(cas)
    stat = res["statut"]
    g = res.get("gouvernant")
    blocs = _blocs(res)
    refus = stat == ET.REFUS or not g
    if refus:
        niv = "x"
        verdict = f'<div class="verdict"><div class="gov"><b>Calcul impossible</b>{C.symb_math((res.get("messages") or ["données manquantes"])[0])}</div></div>'
    else:
        niv = _niveau_cas(res)
        el_g = next((e for e in res["elements"] if e["cle"] == g["cle"]), {})
        cal_g = CALCULS.get(g["cle"], "")
        ouvre = f' data-calcul="{cal_g}" title="Voir le calcul"' if cal_g and (blocs.get(cal_g) or {}).get("groupes") else ""
        verdict = (f'<div class="verdict"{ouvre}>{C.chip(C.pct(res["taux_max"]), niv, xl=True)}<div class="gov"><b>{C.esc(g["libelle"].split(" · ")[0])}</b>'
                   f'{_comparaison(el_g, blocs) if el_g else ""}</div></div>')
        verdict += "".join(C.message(C.symb_math(ET.A_VERIFIER + x) + (_poser_Q(cas) if x == CH.Q_NON_PRISE else ""), True) for x in res["a_verifier"])
    resultats = [res if i == etat["actif"] else ET.verifier(c) for i, c in enumerate(etat["cas"])]
    opt = _optimaux(cas) if avec_optimaux and stat != ET.REFUS else {}
    roles = ET.roles_du_cas(cas)
    groupes: Dict[int, List] = {0: [], 1: []}
    for e in res.get("elements", []):
        nom, piece = _nom_et_piece(e)
        o = opt.get(e["cle"])
        leger = f"Plus léger qui tient : {ecrite(o['nom'])} · {o['taux']} %" if o and not o["retenu"] else ""
        cal = CALCULS.get(e["cle"], "")
        if cal and not (blocs.get(cal) or {}).get("groupes"):
            cal = ""
        row = C.ligne_verif(nom, _comparaison(e, blocs), C.pct(e["taux"]), C.niveau(e["taux"]), calcul=cal, pk=e["cle"] if e["cle"] in roles else "",
                            piece=C.esc(piece), gov=bool(g and e["cle"] == g["cle"]), leger=leger)
        groupes[0 if e["cle"] in ET.ROLES else 1].append((e, cal, row))
    hyps = _hypotheses(res) if stat != ET.REFUS else []
    html_blocs, volets = "", ""
    fixation = res.get("fixation") or {}
    for i, titre in enumerate(BLOCS):
        refusees = _refusees(res, cas["fixation"]) if i == 1 else []
        if not groupes[i] and not refusees:
            continue
        t = max((e["taux"] for e, _, _ in groupes[i]), default=None)
        nb_ = _niveau(res, t)
        if i == 1:
            # la fixation porte l'état que le MOTEUR lui donne — une pièce refusée, une règle violée sous 100 % — et non la
            # couleur des seules pièces calculées
            sf = fixation.get("statut")
            nb_ = "x" if sf == ET.REFUS else C.pire_niveau((nb_, C.NIVEAUX.get(sf, "p")))
        efforts = _charges_txt(res) if i == 0 else C.esc(fixation.get("libelle", "").capitalize())
        html_blocs += E.bloc(i, titre, CLASSES_BLOC.get(C.STATUTS[nb_][0], "inc"),
                             C.STATUTS[nb_][1] + ("" if nb_ == "x" else f" · {C.pc(C.pct(t))}{C.NBSP}%"), efforts,
                             "".join(r for r, _ in refusees) + "".join(r for _, _, r in groupes[i]), theme=True)
        volets += _fenetre_bloc(i, [c for _, c, _ in groupes[i] if c], blocs, hyps, [li for _, li in refusees])
    # (audit du 28/11/2026, GC-E19) les symboles des messages composés comme ailleurs (Q_r → Q<sub>r</sub>) ; GC-E21 : en refus,
    # le premier message est déjà le verdict — il n'est pas répété — et la masse (rien n'est calculé) ne s'écrit pas ; ce qui
    # reste à vérifier est déjà dit sous le verdict
    msgs = [m for m in (res.get("messages", [])[1:] if refus else res.get("messages", [])) if not m.startswith(ET.A_VERIFIER)]
    messages = "".join(C.message(_efforts_lies(C.symb_math(msg)), msg.startswith("Refus") or "DÉPASSÉ" in msg) for msg in msgs)
    # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos`` ; la masse de l'acier ne se lit que là)
    pied = C.infos(("Masse indicative de l'acier", f'{C.fr(res.get("masse") or 0, 0)}{C.NBSP}kg')) if not refus and res.get("masse") else ""
    nom = C.esc(cas.get("nom") or f"G{etat['actif'] + 1}")
    dims = f'{C.esc(res.get("type_libelle", ""))} · {C.esc((res.get("geometrie") or {}).get("phrase", ""))}'
    html_res = (f'<div class="pbody">{E.tete_resultats(nom, dims)}{verdict}<div class="et-blocs">{html_blocs}</div>{messages}{pied}</div>')
    # les fenêtres de calcul des pièces (celles des blocs, « tout le calcul », sont déjà faites)
    for k, b in blocs.items():
        if not b.get("groupes"):
            continue
        lignes = _tableau(k, b)
        sous = f"{C.symb_math(b['cas'])} · les formules de la note" if b.get("cas") else "les formules de la note"
        pied_ck = f'<div class="ck-autres">Autres cas : {C.symb_math(b["autres"])}</div>' if b.get("autres") else ""
        volets += C.fenetre_calcul(k, TITRES_CALCUL.get(k, k), sous, hyps, lignes, _detail(b), pied_ck)
    # la toile : une feuille par vue du moteur, sous son en-tête technique
    vues = [] if stat == ET.REFUS else [{"cle": k, "titre": t, "court": VUES_COURTES.get(k, t), "svg": SC.svg(d, f"gc_{k}"), "entete": _entete(res, t)}
                                        for k, t, d in SC.vues(res)]
    # le statut de la NOTE (dès deux garde-corps) : le moins bon de ses éléments ; seul, le verdict le dit déjà
    statut = C.statut(C.pire_niveau(map(_niveau_cas, resultats))) if len(resultats) > 1 else ""
    return {"resultat": html_res, "volets": volets, "vues": vues, "phrase": "", "statut_html": statut, "resume": resume_note(etat, resultats),
            "donnees": arbre(etat, res, resultats), "elements": elements(etat, resultats)}


# ------------------------------------------------------------------ la note PDF
# le générateur VALIDÉ de l'écran Streamlit (acier/garde_corps/note.py), deux pages par garde-corps de la note — trois
# quand une colonne ne tient pas (sa page de suite) — qu'il pose lui-même dans la note (``poser``, api_web/note_cas.py) ;
# l'identification imprimée est celle de la note du site
NOTE = NC.Generateur("acier.garde_corps.note", "Garde-corps", None,
                     ("acier/garde_corps/note.py", "acier/garde_corps/methode.py") + NC.PEINTRE_SCENES)


def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
    """« note_pdf » : la note de calcul PDF de TOUTE la note (chaque garde-corps, deux pages, trois avec une page de
    suite), faite par le générateur validé de l'écran Streamlit ; ``infos`` : le nom, le chantier, l'indice et la date
    de la note du site."""
    if quoi != "note_pdf":
        return None
    return NC.fichier(NOTE, etat, infos)


# ------------------------------------------------------------------ le sélecteur
def selecteur(etat: Dict, role: str, familles: Optional[Sequence[str]] = None, froid: bool = True) -> str:
    """Le sélecteur de profilé d'un rôle : les sections du moteur TRIÉES PAR MASSE, le retenu et l'optimal marqués, une
    fenêtre autour d'eux ; les familles cochées filtrent (les puces du haut)."""
    cas = _cas(etat)
    fams = tuple(familles) if familles else FAMILLES_DEFAUT.get(role, ())
    groupes = sorted({"creux" for f in fams if f in ("RHS", "SHS", "CHS")} | ({"froid"} if froid and any(f in ("RHS", "SHS", "CHS") for f in fams) else set())
                     | ({"plats"} if "PLAT" in fams else set()) | ({"ronds"} if "ROND" in fams else set()))
    cands = sorted((c for c in ET.candidats(cas, role, groupes, 25.0) if c["section"]["famille"].replace("-F", "") in fams), key=lambda c: c["masse"])
    best = ET.plus_leger(cands)
    cur = (ET.spec_du_role(cas, role) or {}).get("nom")
    noms = [c["section"]["nom"] for c in cands]
    i_o = noms.index(best["section"]["nom"]) if best else 0
    i_c = noms.index(cur) if cur in noms else i_o

    def prop(sec):
        fam = sec["famille"]
        norme = ("EN 10219 · formé à froid" if fam.endswith("-F") else "EN 10210 · fini à chaud") if fam.replace("-F", "") in ("RHS", "SHS", "CHS") else "barre pleine"
        vals = [f"A = {C.fr(sec['A'], 2)} cm²"] + ([f"I<sub>y</sub> = {C.fr(sec['Iy'], 2)} cm⁴"] if sec.get("Iy") else []) \
            + ([f"W<sub>el,y</sub> = {C.fr(sec['Wel_y'], 2)} cm³"] if sec.get("Wel_y") else [])
        return " · ".join([norme] + vals)
    rows = [{"nom": c["section"]["nom"], "libelle": ecrite(c["section"]["nom"]), "col": C.fr(c["masse"], 2), "taux": C.pct(min(c["taux"], 9.99)), "niveau": C.niveau(c["taux"]),
             "cur": c["section"]["nom"] == cur, "opt": best is not None and c["section"]["nom"] == best["section"]["nom"], "prop": prop(c["section"])}
            for c in cands]
    filtres = "".join(f'<button type="button" class="fchip{" on" if f in fams else ""}" data-famille="{f}">{LIB_FAMILLES[f]}</button>' for f in FAMILLES.get(role, ()))
    if any(f in ("RHS", "SHS", "CHS") for f in FAMILLES.get(role, ())):
        filtres += f'<button type="button" class="fchip{" on" if froid else ""}" data-froid="1">Formés à froid</button>'
    return C.selecteur(role, f"{ET.LIBELLES.get(role, role)} · profilé", "triés par masse · un clic retient la section", filtres, rows,
                       max(0, min(i_o, i_c) - 4), "kg/m")
