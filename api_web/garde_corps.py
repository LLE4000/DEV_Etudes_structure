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
from acier.soudures import controles as SCT
from acier.profiles.designation import ecrite         # (lot DH, étape 4, P9 — K4.7) les désignations écrites ; les clés restent brutes
from acier.garde_corps import types as TY

from . import commun as C
from . import dessin_kit as DK
from . import fleche as FL
from . import etabli_compact as E
from . import garde_corps_dessin as GD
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
    """H dans l'en-tête de la rubrique : la valeur saisie, écrite comme dans son champ (« 1 300 »), ou, champ vidé, la valeur par
    défaut que le moteur prend, dite comme telle (« 1 100 (défaut) ») — jamais « H » sans valeur."""
    return C.saisie(h) if h is not None else f"{C.saisie(GE.H_DEFAUT)} (défaut)"


# ------------------------------------------------------------------ les choix qui se VOIENT (25/12/2026)
# Le type du garde-corps et celui de sa fixation se choisissent sur un petit dessin, l'usage sur sa lettre : un appui, pas un
# menu. Les pictogrammes sont des traits (40 × 26), à la couleur du texte ; ils ne disent rien que le libellé ne dise.
_SOL = '<path class="sol" d="M1 24.5h38"/>'
_POTEAUX = '<path class="pp" d="M5 4v20M35 4v20"/>'
_MC = '<path class="mc" d="M2.5 4.5h35"/>'
PICTOS_TYPE = {
    "barreaudage": _SOL + _POTEAUX + _MC + '<path d="M5 20.5h30"/><path d="M10 5v15M15 5v15M20 5v15M25 5v15M30 5v15"/>',
    "lisses": _SOL + _POTEAUX + _MC + '<path d="M5 9.5h30M5 14.5h30M5 19.5h30"/>',
    "panneau": _SOL + _POTEAUX + _MC + '<path d="M5 20.5h30"/><rect class="pn" x="8" y="7.5" width="24" height="10.5" rx="1"/><path d="M11 15l5-5M14.5 16l5-5"/>',
    "main_courante": _SOL + _POTEAUX + _MC,
    "murale": ('<rect class="mur" x="1" y="1" width="38" height="24" rx="2"/><path class="mc" d="M3 12.5h34"/>'
               '<rect class="pl" x="9" y="9.5" width="3.5" height="6" rx=".8"/><rect class="pl" x="27.5" y="9.5" width="3.5" height="6" rx=".8"/>'),
}
TYPES_COURTS = {"barreaudage": "Barreaux", "lisses": "Lisses", "panneau": "Panneau", "main_courante": "Main courante", "murale": "Murale"}
PICTOS_FIXATION = {
    "platine": ('<path class="sol" d="M2 20.5h36"/><path class="pp" d="M20 2v15.5"/><rect class="pl" x="11" y="17.5" width="18" height="3" rx=".6"/>'
                '<path d="M14.5 20.5v4.5M25.5 20.5v4.5"/>'),
    "laterale": ('<rect class="mur" x="2" y="10" width="20" height="15" rx="1"/><path class="pp" d="M25.5 2v20"/>'
                 '<rect class="pl" x="22" y="12" width="2.2" height="10" rx=".5"/><path d="M22 15h-6M22 19h-6"/>'),
    "soudee": '<path class="pp" d="M4 21h32"/><path class="pp" d="M20 2v17.5"/><path class="pl" d="M16.2 19.6h2.6v-3.2zM23.8 19.6h-2.6v-3.2z"/>',
    "scellee": ('<rect class="mur" x="2" y="12" width="36" height="13" rx="1"/><path class="pp" d="M20 2v19"/>'
                '<path class="tr" d="M16.5 12v10.5h7V12"/>'),
}
USAGES_COURTS = {"C2-C4": "C2–C4", "ind": "Ind.", "perso": "Libre"}


def _picto(traits: str) -> str:
    return f'<svg class="gc-pi" viewBox="0 0 40 26" aria-hidden="true" focusable="false">{traits}</svg>'


def tuiles(chemin: Sequence, valeur, options: Sequence[tuple], classe: str = "") -> str:
    """Un choix en TUILES (un bouton par option, comme les segments : ``data-chemin`` et ``data-valeur``) : (valeur, corps HTML,
    survol). La tuile choisie est allumée ; un appui sur une autre la choisit."""
    bt = "".join(f'<button type="button" class="gc-tu{" on" if k == valeur else ""}" data-chemin="{C._attr_chemin(chemin)}" data-sorte="choix" '
                 f'data-valeur="{C.esc(k)}" title="{C.esc(survol)}" aria-pressed="{"true" if k == valeur else "false"}">{corps}</button>'
                 for k, corps, survol in options)
    return f'<div class="gc-tuiles et-cible{" " + classe if classe else ""}">{bt}</div>'


def bouton_section(role: str, nom: str) -> str:
    """Le bouton qui ouvre le SÉLECTEUR de la section d'une pièce : il a l'allure d'un menu et dit la section choisie."""
    return (f'<button type="button" class="field select gc-pk" data-pk="{C.esc(role)}" title="Choisir la section">'
            f'<span class="v">{C.esc(ecrite(nom) if nom else "—")}</span>{C.icon("chevron-down")}</button>')


def _qui_tiendrait(e: Dict, opt: Dict) -> str:
    """Sous la ligne d'une pièce QUI NE TIENT PAS, dans les résultats : la section la plus légère qui tient, et le bouton qui la
    pose — la réponse à « que faut-il ? », là où le défaut se lit. Rien quand la pièce tient (une section plus légère reste dans
    le sélecteur, à son étoile). Ce n'est pas une saisie : c'est un résultat qu'on retient d'un appui."""
    o = (opt or {}).get(e["cle"])
    if e["taux"] is None or e["taux"] <= 1 or not o or o["retenu"]:
        return ""
    return (f'<div class="gc-sugg">{C.icon("star")}<span><b>{C.esc(ecrite(o["nom"]))}</b> tient</span>'
            f'<button type="button" class="btn sm primary" data-choisir="{C.esc(e["cle"])}" data-nom="{C.esc(o["nom"])}">Appliquer</button></div>')


def volet(cle: str, corps: str, titre: str = "Plus de réglages", resume: str = "") -> str:
    """Les réglages RARES d'une rubrique, repliés sous une ligne (l'écran garde ouvert un volet qu'on a ouvert : data-volet)."""
    return (f'<details class="et-volet gc-plus" data-volet="{C.esc(cle)}"><summary>{C.icon("chevron-right")}<span class="t">{C.esc(titre)}</span>'
            f'<span class="r">{resume}</span></summary><div class="et-volet-c rows">{corps}</div></details>')


def formulaire(etat: Dict, res: Optional[Dict] = None, opt: Optional[Dict] = None) -> str:
    """Les cinq rubriques du garde-corps ouvert : 1 Géométrie, 2 Profilés, 3 Charges, 4 Fixation, 5 Hypothèses (secondaire).
    Ce qu'on règle tous les jours se voit ; ce qu'on règle rarement est replié sous « Plus de réglages ». Les sections des
    pièces se choisissent ICI (rubrique Profilés) ou sur le dessin — plus dans la colonne des résultats (charte E1). Chaque
    champ est lié à un chemin de l'état ; les aides sont au survol de ⓘ. ``opt`` : le plus léger qui tient, par rôle."""
    cas = _cas(etat)
    res = res if res is not None else ET.verifier(cas)
    g, ch, rp, fx, m = cas["geometrie"], cas["charges"], cas["remplissage"], cas["fixation"], cas["methode"]
    L, L2 = C.ligne, C.ligne2
    geo = res.get("geometrie") or {}
    roles = ET.roles_du_cas(cas)

    def section_de(role):
        return (ET.spec_du_role(cas, role) or {}).get("nom")
    # 1 · la géométrie : le type (sur son dessin), la forme, la hauteur, la longueur et l'entraxe de chaque tronçon
    typ_gc = TY.type_de(cas)
    s1 = (tuiles(["type"], typ_gc, [(k, _picto(PICTOS_TYPE[k]) + f"<span>{C.esc(TYPES_COURTS[k])}</span>", v["libelle"] + " — " + v["description"])
                                    for k, v in TY.TYPES.items()])
          + L("Forme", C.segments(["geometrie", "forme"], g.get("forme"), [(k, v[:1].upper() + v[1:]) for k, v in GE.FORMES.items()]), full=True)
          + L("hauteur", C.num(["geometrie", "H"], g.get("H"), "mm", auto=H_VIDE), "H", _aide_H(cas)))
    n = GE.N_TRONCONS.get(g.get("forme", "droit"), 1)
    plus1 = ""
    for i in range(n):
        tr = g["troncons"][i]
        s1 += ((f'<div class="grp">Tronçon {i + 1}</div>' if n > 1 else "")
               + L("longueur", C.num(["geometrie", "troncons", i, "L"], tr.get("L"), "mm"), "L")
               + L("entraxe maxi", C.num(["geometrie", "troncons", i, "s_max"], tr.get("s_max"), "mm"), "s",
                   "La longueur est répartie en travées égales ne dépassant pas cet entraxe, sauf si des entraxes sont saisis."))
        plus1 += L("Entraxes imposés" + (f" · {i + 1}" if n > 1 else ""),
                   C.texte(["geometrie", "troncons", i, "entraxes"], texte_entraxes(tr.get("entraxes")), "réguliers"), full=True)
    plus1 = (L("pente", C.num(["geometrie", "pente"], g.get("pente"), "°", mini=0, maxi=60), "α", "Garde-corps d'escalier ; 0 : horizontal.")
             + plus1
             + L("Début", C.choix(["geometrie", "debut"], g.get("debut"), list(GE.EXTREMITES.items())), full=True)
             + L("Fin", C.choix(["geometrie", "fin"], g.get("fin"), list(GE.EXTREMITES.items())), full=True))
    if geo.get("sans_montant"):
        plus1 += C.aide("Sans montant : la main courante porte de mur à mur (les deux bouts ancrés, une seule travée).")
    regles1 = [x for x in ((f"pente {C.nb(g.get('pente'))}°" if g.get("pente") else ""),
                           ("entraxes imposés" if any(tr.get("entraxes") for tr in g["troncons"][:n]) else "")) if x]
    s1 += volet("gc-geo", plus1, resume=" · ".join(regles1))
    # 2 · les profilés : la section de chaque pièce (le sélecteur), et ce qui tiendrait quand elle ne tient pas
    rpt = rp.get("type")
    s2 = ""
    if "montant" in roles:
        s2 += L("Montant", bouton_section("montant", section_de("montant")), full=True)
    if "console" in roles:
        s2 += L("Console", bouton_section("console", section_de("console")), full=True)
    s2 += L("Main courante", bouton_section("lisse", section_de("lisse")), full=True)
    if rpt == "barreaux":
        basses = _noms_sections(["creux", "froid", "plats", "ronds"])
        cur = (rp.get("section_basse") or {}).get("nom")
        s2 += (L("Barreaux", bouton_section("barreau", section_de("barreau")), full=True)
               + L("entraxe des barreaux", C.num(["remplissage", "entraxe"], rp.get("entraxe"), "mm"), "e<sub>b</sub>")
               + L("Lisse basse", C.choix(["remplissage", "section_basse", "nom"], cur, [(x, ecrite(x)) for x in ([cur] if cur not in basses else []) + basses]),
                   full=True, aide="Elle fixe la portée des barreaux ; elle n'est pas vérifiée.")
               + L("axe de la lisse basse", C.num(["remplissage", "h_bas"], rp.get("h_bas"), "mm"), "h<sub>bas</sub>", "Au-dessus de la platine."))
    elif rpt == "lisses":
        s2 += (L("Lisses", bouton_section("lisse_inter", section_de("lisse_inter")), full=True)
               + L("nombre de lisses", C.num(["remplissage", "n_lisses"], rp.get("n_lisses"), "", entier=True, mini=1), "n")
               + L("entraxe des lisses", C.num(["remplissage", "entraxe_lisses"], rp.get("entraxe_lisses"), "mm"), "e<sub>l</sub>")
               # (25/12/2026) l'aide des câbles se LIT, là où l'on règle les lisses : les tuiles du type ne la portent qu'au survol, et un
               # survol ne se fait pas au doigt (un manque que tests/test_garde_corps_charges.py a trouvé sur l'écran refait)
               + C.aide(TY.CABLES))
    elif rpt == "panneau":
        s2 += (L("axe de la lisse basse", C.num(["remplissage", "h_bas"], rp.get("h_bas"), "mm"), "h<sub>bas</sub>")
               + C.aide("Panneau : à justifier par son fournisseur. " + TY.CABLES))
    # (audit du 28/11/2026, GC-E11) le modèle de la main courante, celui de l'écran Streamlit : un réglage rare
    s2 += volet("gc-pf", L("Main courante", C.segments(["lisse", "appuis"], cas["lisse"].get("appuis", "deux"), [("deux", "2 appuis"), ("continue", "Continue")]), full=True,
                           aide="Continue : la charge sur les travées les plus défavorables d'un tronçon ; les montants intérieurs reçoivent la réaction de la poutre "
                                "continue. Travées inégales : la main courante elle-même reste sur deux appuis."),
                resume="main courante continue" if cas["lisse"].get("appuis") == "continue" else "")
    noms2 = [ecrite(x) for x in (section_de("montant") or section_de("console"), section_de("barreau") or section_de("lisse_inter")) if x]
    resume2 = " · ".join(noms2)
    # 3 · les charges : l'usage sur sa lettre, puis les quatre charges (q_h verrouillée hors « Libre »)
    cat = ch.get("categorie")
    usages = [(c[0], f'<b>{C.esc(USAGES_COURTS.get(c[0], c[0]))}</b><small>{_charge(c[2]) if c[2] is not None else "…"}</small>',
               c[1] + (f" — {_charge(c[2])} kN/m" if c[2] is not None else "")) for c in CH.CATEGORIES]
    s3 = (tuiles(["charges", "categorie"], cat, usages, "usages")
          + f'<div class="gc-usage">{C.esc(CH.libelle_categorie(cat).split(" · ")[-1].capitalize())}</div>'
          + '<div class="grp">Main courante</div>'
          + L("horizontale", C.num(["charges", "qh"], ch.get("qh"), "kN/m", nd=CH.DECIMALES, desactive=cat != "perso"), "q<sub>h</sub>", CH.SOURCE_QH)
          + L("verticale", C.num(["charges", "qv"], ch.get("qv"), "kN/m", nd=CH.DECIMALES), "q<sub>v</sub>", CH.SOURCE_QV)
          + L("ponctuelle en tête", C.num(["charges", "Q"], ch.get("Q"), "kN", nd=CH.DECIMALES), "Q",
              f"{CH.SOURCE_Q[:1].upper()}{CH.SOURCE_Q[1:]} ; 0 : non prise. Elle charge la main courante et, posée au droit d'un appui, le montant (ou la console, ou le "
              "mur) et sa fixation."))
    if (ch.get("Q") or 0) > 0:
        # (GC-E11) la combinaison de Q avec q_h, celle de l'écran Streamlit
        s3 += L("Q et q<sub>h</sub>", C.segments(["methode", "comb"], m.get("comb", "somme"), [("somme", "Ensemble"), ("max", "Séparées")]), full=True,
                aide="Ensemble : Q s'ajoute à q_h ; séparées : Q seule est un cas à part.")
    if rpt in ("barreaux", "lisses", "panneau"):
        s3 += ('<div class="grp">Remplissage</div>'
               + L("ponctuelle", C.num(["charges", "Qr"], ch.get("Qr"), "kN", nd=CH.DECIMALES), "Q<sub>r</sub>", CH.SOURCE_QR_PONCT)
               + L("pression", C.num(["charges", "qr"], ch.get("qr"), "kN/m²", nd=CH.DECIMALES), "q<sub>r</sub>", CH.SOURCE_QR))
    plus3 = (C.case(["charges", "cumul"], bool(ch.get("cumul")), "Cumuler q<sub>h</sub> et q<sub>v</sub> (cas 1 + 2, côté sûr)")
             + C.case(["charges", "mode_P"], ch.get("mode") == "P", "Saisir directement la charge P par montant"))
    if ch.get("mode") == "P":
        plus3 += L("par montant", C.num(["charges", "P"], ch.get("P"), "kN", nd=CH.DECIMALES), "P")
    regles3 = [x for x in (("q<sub>h</sub> et q<sub>v</sub> cumulées" if ch.get("cumul") else ""), ("P par montant" if ch.get("mode") == "P" else "")) if x]
    s3 += volet("gc-ch", plus3, resume=" · ".join(regles3) or "chaque charge agit seule")
    # 4 · la fixation : son type sur son dessin, puis la soudure, la platine et ses ancrages
    typ = fx.get("type")
    s4 = tuiles(["fixation", "type"], typ, [(k, _picto(PICTOS_FIXATION[k]) + f"<span>{C.esc(v)}</span>", v) for k, v in FIXATIONS_COURTES.items()], "fix")
    if g.get("systeme") == "mur":
        s4 += L("console : mur → axe", C.num(["fixation", "console", "e"], fx["console"].get("e"), "mm"), "e")
    if geo.get("sans_montant"):
        s4 += C.aide("Sans montant : rien à fixer, la main courante est ancrée dans les murs.")
    elif typ == "scellee":
        s4 += C.aide(ET.piece_fixee("Montant scellé : la fixation n'est pas vérifiée ici.", g.get("systeme")))
    else:
        lat = typ == FX.LATERALE and g.get("systeme") == "montants"
        sd = fx["soudure"]
        s4 += '<div class="grp">Soudure</div>' + L("Jonction", C.segments(["fixation", "soudure", "jonction"], sd.get("jonction"), list(JONCTIONS.items())), full=True)
        if sd.get("jonction") == "angle":
            s4 += L("gorge", C.num(["fixation", "soudure", "a"], sd.get("a"), "mm"), "a")
        elif sd.get("jonction") == "partielle":
            s4 += (L("pénétration", C.num(["fixation", "soudure", "p"], sd.get("p"), "mm"), "p")
                   + L("renfort", C.num(["fixation", "soudure", "renfort"], sd.get("renfort"), "mm"), "a<sub>r</sub>", "0 : sans renfort."))
        if typ in ("platine", FX.LATERALE):
            pl, an = fx["platine"], fx["ancrage"]
            s4 += '<div class="grp">Platine</div>'
            if lat:
                s4 += L("descente", C.num(["fixation", "platine", "d_h"], pl.get("d_h"), "mm"), "d<sub>h</sub>", "Du dessus de dalle au haut de la platine.")
            s4 += (L("hauteur" if lat else "côté", C.num(["fixation", "platine", "bp"], pl.get("bp"), "mm"), "b<sub>p</sub>",
                     "Hauteur de la platine." if lat else "Dimension de la platine dans le sens de l'effort.")
                   + L("largeur", C.num(["fixation", "platine", "lp"], pl.get("lp"), "mm"), "l<sub>p</sub>")
                   + L("épaisseur", C.num(["fixation", "platine", "tp"], pl.get("tp"), "mm"), "t<sub>p</sub>")
                   + '<div class="grp">Ancrages</div>'
                   + L("Ancrage", C.segments(["fixation", "ancrage", "type"], an.get("type"), [("cheville", "Chevilles"), ("boulon", "Boulons")]), full=True)
                   + L("entraxe des rangées", C.num(["fixation", "ancrage", "ex"], an.get("ex"), "mm"), "e<sub>x</sub>")
                   + L("par rangée", C.num(["fixation", "ancrage", "n_par_rangee"], an.get("n_par_rangee"), "", entier=True, mini=1, maxi=4), "n")
                   + L("entraxe dans la rangée", C.num(["fixation", "ancrage", "ey"], an.get("ey"), "mm"), "e<sub>y</sub>"))
            if an.get("type") == "boulon":
                s4 += L2(("boulon", C.choix(["fixation", "ancrage", "boulon"], an.get("boulon"), [(b, b) for b in FX.boulons()]), ""),
                         ("classe", C.choix(["fixation", "ancrage", "classe_boulon"], an.get("classe_boulon"), [(c, c) for c in FX.classes()]), ""))
            else:
                # (audit du 23/12/2026, CORN-14) le trou de la platine vient du diamètre écrit dans le nom : il se lit à côté —
                # (25/12/2026) au bout du champ, en gris : le libellé « Cheville, trou de 14 mm » passait sur deux lignes
                s4 += (L("Cheville", C.texte(["fixation", "ancrage", "nom"], an.get("nom"), "désignation", suite=FX.texte_trou(an)), full=True)
                       + L("traction, par cheville", C.num(["fixation", "ancrage", "NRd"], an.get("NRd"), "kN"), "N<sub>Rd</sub>",
                           "Valeur de calcul en traction de l'ETA, pour le béton et la profondeur du projet.")
                       + L("cisaillement, par cheville", C.num(["fixation", "ancrage", "VRd"], an.get("VRd"), "kN"), "V<sub>Rd</sub>"))
        else:
            s4 += L("épaisseur de platine", C.num(["fixation", "platine", "tp"], fx["platine"].get("tp"), "mm"), "t<sub>p</sub>")
    # 5 · les hypothèses (secondaire : la méthode et ses coefficients)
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
    resume1 = f"H {_h_tete(g.get('H'))}" + (f" · L {C.metres(sum(trs) / 1000)} m" if trs else "")
    resume4 = FIXATIONS_COURTES.get(typ, "")
    # chaque rubrique nomme la VUE du dessin qui la montre (data-vue-de) : l'écran l'affiche quand on ouvre la rubrique
    return (C.section(1, "Géométrie", resume1, s1, True, "gc")
            + C.section(2, "Profilés", resume2, s2, False, "pf")
            + C.section(3, "Charges", _resume_charges(ch), s3, False, "ch")
            + C.section(4, "Fixation", resume4, s4, False, "fx")
            + C.section(5, "Hypothèses", f"{MODES.get(m.get('mode'))} · {m.get('nuance')} · flèche {_fleche_txt(m, g.get('systeme', 'montants'), bool(geo.get('sans_montant')), court=True, laterale=bool(geo.get('laterale')))}", s6, False, "me",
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


def _charge(x: Optional[float]) -> str:
    """Une charge telle que saisie, au moins les décimales de son champ (``charges.DECIMALES``) : « 0,50 », « 0,905 »."""
    return C.saisie(x, CH.DECIMALES, 3)


def _resume_charges(ch: Dict) -> str:
    """Le résumé de la rubrique Charges : la catégorie et q_h ; en mode P, la charge P par montant, qui gouverne (GC-E20)."""
    if ch.get("mode") == "P":
        return f"P {_charge(ch.get('P'))} kN par montant"
    return f"{CH.libelle_categorie(ch.get('categorie'))} · q<sub>h</sub> {_charge(ch.get('qh'))} kN/m"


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


def arbre(etat: Dict, res: Optional[Dict] = None, resultats: Optional[List[Dict]] = None, opt: Optional[Dict] = None) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne du
    garde-corps ouvert (son nom, qu'un clic modifie ; la liste des garde-corps de la note ; copier, supprimer), que
    l'écran pose dans l'en-tête du panneau, puis ses six rubriques."""
    resultats = resultats or [ET.verifier(c) for c in etat["cas"]]
    noms = [(c.get("nom") or f"G{i + 1}", _dims(c, r), False) for i, (c, r) in enumerate(zip(etat["cas"], resultats))]
    return E.arbre(GARDE_CORPS, noms, etat["actif"], formulaire(etat, res, opt), "gardecorps", compact=True)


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
            f_html = f"{C.symb_math(sv)} = {C.terme_fx(formule)}" if formule else C.symb_math(sv)
            # (lot DH, étape 4, P9 — K4.4/K5.3b, D4 a ; décision du bureau du 19/12/2026) une LIMITE que le moteur écrit
            # telle que tapée (une saisie : son terme porte ses décimales — N_Rd, V_Rd d'une cheville en Eurocode, la flèche
            # admissible en mm) s'écrit comme saisie : « ≤ 9,125 kN », « ≤ 10,25 mm » (avant « 9,1 », « 10,3 » : une limite
            # plus favorable que la saisie) ; la valeur, au dixième ou au centième, prend les décimales qui la départagent
            # de la limite écrite (``commun.ecart`` : jamais « 9,00 > 9,0 »)
            lim_saisie = len(terme_l) > 2
            valeur = f"{C.ecart(vv, vl, 2 if abs(vv) < 10 else 1, 1, 3 if lim_saisie else 1)} {u}".strip()
            limite = f"{C.symb_math(sl)} = {C.saisie(vl, 0, 3 if lim_saisie else 1)} {u}".strip()      # (« 11 mm », comme sa ligne de calcul)
        else:
            f_html = f"{C.symb_math(s.nom)} = {C.terme_fx(FO.morceaux(s)[0][1])}"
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


# le critère d'une ligne du TABLEAU des résultats, en un mot (la fenêtre de calcul garde le nom entier et sa formule)
CRITERES_MOTS = {"Contrainte équivalente": "Contrainte", "Cisaillement": "Cisaillement", "Flèche": "Flèche", "Contrainte": "Contrainte",
                 "Ancrages · traction": "Traction", "Ancrages · cisaillement": "Cisaillement",
                 "Ancrages · traction et cisaillement": "Interaction", "Platine · flexion": "Flexion", "Platine · ailes": "Ailes",
                 "Cordons de soudure": "Cordons", "Déversement": "Déversement"}


def _critere(e: Dict, blocs: Dict) -> tuple:
    """(le critère qui gouverne la pièce, en un mot ; sa valeur face à sa limite, « 7,01 ≤ 11 mm ») — la première ligne du
    tableau de sa fenêtre de calcul. Sans tableau (une pièce sans détail) : le critère du moteur, rien à comparer."""
    lignes = _lignes_calcul(e, blocs)
    if not lignes:
        crit = ME.critere_texte(e["critere"]) if e["cle"] in ET.ROLES else e["critere"]
        return C.esc(_majuscule(crit)), ""
    li = lignes[0]
    valeur = li["valeur"].partition(" ")[0]
    return CRITERES_MOTS.get(li["nom"], C.esc(li["nom"])), f'{valeur} {"≤" if li["t"] <= 1 else "&gt;"} {li["limite"].split(" = ")[-1]}'


def ligne_piece(e: Dict, blocs: Dict, calcul: str, gov: bool, suite: str = "") -> str:
    """UNE pièce dans le tableau des résultats, sur la grille commune à toutes les lignes : son nom et sa section, son taux ;
    dessous, le critère qui la gouverne, ce qu'il compare, la jauge. Rien ne s'y choisit (la section se choisit à gauche ou sur
    le dessin, charte E1) ; la ligne ouvre sa fenêtre de calcul."""
    nom, piece = _nom_et_piece(e)
    mot, cmp_ = _critere(e, blocs)
    taux, niv = C.pct(e["taux"]), C.niveau(e["taux"])
    txt, titre = C._taux_txt(taux)
    ouvre = f' data-calcul="{C.esc(calcul)}" title="Voir le calcul"' if calcul else ""
    return (f'<div class="el gcl{" gov" if gov else ""}{" fixe" if not calcul else ""}"{ouvre}>'
            f'<b class="n">{C.esc(nom)}</b><span class="s">{C.esc(piece)}</span><span class="pct {niv}"{titre}>{txt}</span>'
            f'<span class="k">{mot}</span><span class="c">{cmp_}</span>'
            f'<div class="bar"><b class="{niv}" style="width:{C._largeur(taux)}%"></b></div></div>{suite}')


def groupe_pieces(i: int, titre: str, rows: str) -> str:
    """Un groupe du tableau (« Profilés », « Fixation ») : son titre, le bouton de tout son calcul, ses lignes."""
    return (f'<section class="gc-grp" data-theme="{i}"><div class="gc-gh"><span>{C.esc(titre)}</span>'
            f'<button type="button" class="et-tout" data-calcul="s{i}" title="Tout le calcul">{C.icon("file-text")}</button></div>'
            f'{rows}</section>')


def _motif(message: str) -> str:
    """Le motif d'un refus, sans son mot d'en-tête, la première lettre en capitale."""
    m = message.removeprefix("Refus : ").strip()
    return _majuscule(m)


def avis(objet: str, raison: str = "", bouton: str = "") -> str:
    """Ce qui reste À VÉRIFIER, sur une ligne : ``objet`` se lit ; ``raison`` s'ouvre d'un appui — l'aide du site, ``.aide[title]`` :
    la même bulle sur les trois formats, un survol ne se fait pas au doigt ; ``bouton`` : ce qui le règle d'un appui."""
    return C.avis(C.symb_math(_majuscule(objet)), raison, bouton)


_majuscule = C.majuscule            # (la règle est commune : ``commun.majuscule``)


def _phrase_courte(res: Dict) -> str:
    """Le garde-corps en une ligne, sous son nom : le type, la longueur, les travées (le détail des entraxes est sur le dessin)."""
    geo = res.get("geometrie") or {}
    n = len(geo.get("travees") or [])
    L = geo.get("L_total")
    bouts = [C.esc(res.get("type_libelle", ""))]
    if L:
        bouts.append(f"{C.metres(L / 1000)}{C.NBSP}m")
    if n:
        bouts.append(f"{n}{C.NBSP}travée{'s' if n > 1 else ''}")
    return " · ".join(b for b in bouts if b)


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


# les vues de l'ÉCRAN, dans l'ordre où l'on s'en sert : l'élévation qui se règle, la coupe, la fixation et sa platine, le plan
# (un garde-corps droit n'en a pas besoin : c'est un trait), la section
GESTE = "touchez une cote ou une pièce"


def _titre_vue(titre: str, sous: str = "") -> str:
    """L'en-tête d'une vue : son titre, sur une ligne (25/12/2026 — le type, l'acier, la géométrie et les charges se lisaient
    trois fois : ici, dans les données et dans les résultats)."""
    return f'<div class="l1"><b>{C.esc(titre)}</b>{f"<span>{C.esc(sous)}</span>" if sous else ""}</div>'


def _refaire(res: Dict, cle: str):
    """La vue ``cle`` construite autour d'une taille de texte (``schemas.Papier`` : ses cotes et ses marges suivent) — l'écran la
    demande pour la tablette debout et le téléphone (``dessin_kit``) ; ``page=False`` : elle écrit elle-même, sous elle, ce que la
    page de la note porte."""
    fn, opt = next(f for c, _t, f in SC.VUES if c == cle), SC.options_schemas()
    return lambda taille, fini: fn(res, opt, papier=SC.Papier(taille, 9.0 / taille, C.largeur_ecran, fini, page=False))


def vues_ecran(res: Dict, cas: Dict) -> List[Dict]:
    """Les vues du garde-corps à l'écran. L'élévation, les charges et la fixation se RÈGLENT sur le dessin
    (``garde_corps_dessin``) ; le plan (un garde-corps en L ou en U) et les sections sont les dessins de la note, composés
    pour chaque feuille (``dessin_kit`` : leurs textes à 9 px au moins sur la tablette debout et au téléphone)."""
    geo = res.get("geometrie") or {}
    if not (float(geo.get("H") or 0) > 0 and float(geo.get("L_total") or 0) > 0 and any(geo.get("entraxes") or [])):
        return []                                  # rien à dessiner : une hauteur ou une longueur nulle

    def vue(cle: str, titre: str, svg: str, sous: str = "") -> Dict:
        return {"cle": cle, "titre": titre, "court": titre, "svg": svg, "entete": _titre_vue(titre, sous), "echelle": False}
    out = [vue("elevation", "Élévation", GD.elevation(res, cas), GESTE), vue("coupe", "Charges", GD.charges(res, cas))]
    if not geo.get("sans_montant"):
        out.append(vue("pied", "Fixation", GD.fixation(res, cas)))
    if res.get("statut") == ET.REFUS:
        return out                                 # (une disposition refusée se VOIT sur ces dessins-là, et s'y corrige)
    droit = len([e for e in geo.get("entraxes", []) if e]) <= 1
    for k, t, d in SC.vues(res):
        if k == "section" or (k == "plan" and not droit):
            out.append({"cle": k, "titre": t, "court": VUES_COURTES.get(k, t), "entete": _titre_vue(t),
                        "svg": DK.compositions(f"gc_{k}", t, d, SC.svg, _refaire(res, k))})
    return out


# le tableau de la fixation garde son ORDRE, pièce calculée ou refusée : la soudure, les ancrages, la platine
ORDRE_FIXATION = ("soudure", "ancrage", "platine")


def _ligne_refusee(nom: str, piece: str, etat_txt: str) -> str:
    """Une pièce que le moteur REFUSE, sur la grille des autres : son nom, la pièce, « — » à la place du taux ; dessous, son état."""
    return (f'<div class="el gcl fixe refus"><b class="n">{C.esc(nom)}</b><span class="s">{C.esc(piece)}</span><span class="pct r">—</span>'
            f'<span class="k">{C.esc(etat_txt)}</span><span class="c"></span><div class="bar"></div></div>')


def _refusees(res: Dict, saisie: Dict) -> List[tuple]:
    """Les pièces de la fixation que le moteur REFUSE (``etat._conclure_fixation`` : elles n'ont pas de taux), une entrée par
    BLOC refusé : (ses lignes du tableau [(clé, ligne)], sa ligne de « tout le calcul », les messages du moteur qu'elle porte).
    Le tableau garde ses lignes et leur ordre — une platine refusée y garde ses DEUX lignes, les ancrages et la platine, avec
    « — » à la place du taux et « Non vérifiée » dessous. Le motif se lit UNE fois à l'écran, sous le verdict ; le détail que
    le moteur ajoute (« pourtour : ne compte pas… ») suit le motif dans « tout le calcul », et ne se redit pas au pied.
    Second audit du 23/12/2026, CROI-09 : la ligne disparaissait, et le bloc « Conforme · 55 % » était celui des pièces qui
    restent. 25/12/2026 : une seule ligne « Platine et ancrages », au nom coupé, passait AVANT la soudure."""
    fx = res.get("fixation") or {}

    def bloc(r: Dict, nom: str, piece: str, lignes: List[tuple], prefixe: str) -> tuple:
        msgs = r.get("messages", [])
        motif = " ; ".join(m.removeprefix("Refus : ") for m in msgs if m.startswith("Refus"))
        detail = [m for m in msgs if not m.startswith("Refus")]
        return (lignes, {"nom": f"{nom}<span>{C.esc(piece)}</span>", "formule": " — ".join(C.symb_math(x) for x in [motif, *detail]),
                         "valeur": "—", "limite": "—", "niveau": "r", "etat_txt": "Refus"},     # (un mot court : la case du taux est étroite au téléphone)
                {prefixe + m for m in detail})

    out = []
    s, p = fx.get("soudure"), fx.get("platine")
    if s is not None and s.get("taux") is None:
        piece = FX.texte_soudure(saisie["soudure"]).replace("cordon d'angle ", "gorge ")
        out.append(bloc(s, "Soudure", piece, [("soudure", _ligne_refusee("Soudure", piece, "Non vérifiée"))], "Soudure : "))
    if p is not None and p.get("taux_max") is None:
        ancres = FX.texte_ancrage(saisie["ancrage"], court=True).replace(" chevilles", "")
        platine = FX.texte_platine(saisie).removeprefix("platine ").partition(" mm")[0]
        out.append(bloc(p, "Platine et ancrages", "", [("ancrage", _ligne_refusee("Ancrages", ancres, "Non vérifiés")),
                                                        ("platine", _ligne_refusee("Platine", platine, "Non vérifiée"))], ""))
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
    return (f'<button type="button" class="btn sm" data-agir data-chemin="charges/poser_Q" data-valeur="1" '
            f'title="Poser {_charge(CH.q_tete(cas["charges"]))} kN en tête, en cas séparé">Poser</button>')


def _regles_violees(res: Dict) -> List[str]:
    """Les messages des règles de soudure que le moteur dit VIOLÉES (``regle_violee`` : un contrôle « dépassé », hors résistance)
    alors que le taux du cordon passe. Le verdict est alors « Non conforme » sans qu'aucune ligne du tableau ne dépasse 100 % :
    ces messages en sont la raison — ils se lisent sous le verdict, pas au pied du résultat."""
    s = (res.get("fixation") or {}).get("soudure") or {}
    if not s.get("regle_violee"):
        return []
    violees = {"Soudure : " + c["texte"] for c in SCT.reserves((s.get("res") or {}).get("controles", []))
               if c["etat"] == SCT.DEPASSE and c["famille"] not in (SCT.RESISTANCE, SCT.PIECE)}
    return [m for m in res.get("messages", []) if m in violees]


def _epaissir(t) -> str:
    """Le bouton de l'avertissement « platine souple » : il porte la platine à l'épaisseur que le MOTEUR nomme (``t_souple``, celle
    qui évite le levier dans chaque cas de charge) — l'écran ne la calcule pas, il la pose."""
    return (f'<button type="button" class="btn sm" data-agir data-chemin="fixation/platine/tp" data-valeur="{C.nb(t)}" '
            f'title="Porter la platine à {C.nb(t)} mm d\'épaisseur">Épaissir à {C.nb(t)}{C.NBSP}mm</button>')


def _avis_du_moteur(x: str, res: Dict, cas: Dict) -> str:
    """La ligne d'un « à vérifier » du moteur. Sa raison ne passe dans la bulle que là où l'écran SAIT que l'objet se suffit — la
    charge en tête non prise (« Poser » la règle), la platine souple (« Épaissir à … mm »), la pièce soudée hors du domaine de la
    norme (ses épaisseurs se lisent, la clause est dans la bulle). Tout autre texte s'écrit EN ENTIER : « γ_F = 0,9 » sans
    « coefficient inférieur à 1 » ne dirait rien."""
    if x == CH.Q_NON_PRISE:
        return avis(f"charge en tête de {_charge(CH.q_tete(cas['charges']))}{C.NBSP}kN non prise", x.partition(" : ")[2], _poser_Q(cas))
    t = (res.get("fixation") or {}).get("t_souple")
    if t and x == FX.texte_souple(t):
        objet, _, raison = x.partition(" : ")
        return avis(objet, raison, _epaissir(t))
    if x.startswith("Soudure : ") and x.count(" : ") >= 2:
        objet, _, raison = x.rpartition(" : ")
        return avis(objet, raison)
    return avis(x)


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
    # le VERDICT est un MOT, à côté du nom (25/12/2026 : plus de pourcentage en grand) ; ce qui gouverne se lit dans le
    # tableau, sur SA ligne (marquée) — une information, un endroit (charte E1)
    avis_html = ""
    # en refus, CHAQUE motif se lit sous le verdict (le premier message du moteur, puis tout autre « Refus : … » — deux pièces
    # refusées, deux lignes) : aucun n'attend au pied du résultat
    tous = res.get("messages") or []
    motifs = ([tous[0]] + [m for m in tous[1:] if m.startswith("Refus") and m != tous[0]]) if tous else ["données manquantes"]
    if refus:
        niv = "x"
        avis_html = "".join(C.avis(_efforts_lies(C.symb_math(_motif(m))), grave=True) for m in motifs)
    else:
        niv = _niveau_cas(res)
        # une règle violée sous 100 % : la raison du « Non conforme », en rouge, avant ce qui reste à vérifier
        motifs = _regles_violees(res)
        avis_html = "".join(C.avis(C.symb_math(_motif(m.removeprefix("Soudure : "))), grave=True) for m in motifs)
        # (la charge en tête non prise : sa valeur pour la catégorie dans la phrase, la référence au survol, le bouton qui la pose)
        avis_html += "".join(_avis_du_moteur(x, res, cas) for x in res["a_verifier"])
    resultats = [res if i == etat["actif"] else ET.verifier(c) for i, c in enumerate(etat["cas"])]
    # le plus léger qui tient, par rôle : il ne se cherche que si une pièce ne tient pas (la rubrique Profilés le propose)
    opt = _optimaux(cas) if avec_optimaux and not refus and any((e["taux"] or 0) > 1 for e in res.get("elements", []) if e["cle"] in ET.ROLES) else {}
    groupes: Dict[int, List] = {0: [], 1: []}
    for e in res.get("elements", []):
        cal = CALCULS.get(e["cle"], "")
        if cal and not (blocs.get(cal) or {}).get("groupes"):
            cal = ""
        row = ligne_piece(e, blocs, cal, bool(g and e["cle"] == g["cle"]), _qui_tiendrait(e, opt))
        groupes[0 if e["cle"] in ET.ROLES else 1].append((e, cal, row))
    hyps = _hypotheses(res) if stat != ET.REFUS else []
    html_blocs, volets, ranges = "", "", set()
    for i, titre in enumerate(BLOCS):
        refusees = _refusees(res, cas["fixation"]) if i == 1 else []
        if not groupes[i] and not refusees:
            continue
        # une pièce refusée garde SA place dans le tableau (le tri est stable : toute autre pièce reste où elle est)
        lignes = [(e["cle"], r) for e, _, r in groupes[i]] + [x for ls, _, _ in refusees for x in ls]
        if refusees:
            lignes.sort(key=lambda x: ORDRE_FIXATION.index(x[0]) if x[0] in ORDRE_FIXATION else len(ORDRE_FIXATION))
        html_blocs += groupe_pieces(i, titre, "".join(r for _, r in lignes))
        volets += _fenetre_bloc(i, [c for _, c, _ in groupes[i] if c], blocs, hyps, [li for _, li, _ in refusees])
        ranges.update(*(m for _, _, m in refusees))
    # (audit du 28/11/2026, GC-E19) les symboles des messages composés comme ailleurs (Q_r → Q<sub>r</sub>) ; GC-E21 : en refus,
    # le premier message est déjà le verdict — il n'est pas répété — et la masse (rien n'est calculé) ne s'écrit pas ; ce qui
    # reste à vérifier est déjà dit sous le verdict
    # ; le détail d'une pièce refusée est rangé avec son motif, dans « tout le calcul » (``_refusees``)
    msgs = [m for m in tous if not m.startswith(ET.A_VERIFIER) and m not in motifs and m not in ranges]
    messages = "".join(C.message(_efforts_lies(C.symb_math(msg)), msg.startswith("Refus") or "DÉPASSÉ" in msg) for msg in msgs)
    # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos`` ; la masse de l'acier ne se lit que là)
    pied = C.infos(("Masse de l'acier", f'{C.fr(res.get("masse") or 0, 0)}{C.NBSP}kg', "Indicative")) if not refus and res.get("masse") else ""
    nom = C.esc(cas.get("nom") or f"G{etat['actif'] + 1}")
    resume = resume_note(etat, resultats)
    tete = E.tete_resultats(nom, _phrase_courte(res), C.verdict_mot(niv, None if refus else C.pct(g["taux"])),
                            C.esc((res.get("geometrie") or {}).get("phrase", "")), redit=niv == resume["niveau"])
    html_res = (f'<div class="pbody gcr">{tete}{avis_html}<div class="gc-tab">{html_blocs}</div>{messages}{pied}</div>')
    # les fenêtres de calcul des pièces (celles des blocs, « tout le calcul », sont déjà faites)
    for k, b in blocs.items():
        if not b.get("groupes"):
            continue
        lignes = _tableau(k, b)
        sous = f"{C.symb_math(b['cas'])} · les formules de la note" if b.get("cas") else "les formules de la note"
        pied_ck = f'<div class="ck-autres">Autres cas : {C.symb_math(b["autres"])}</div>' if b.get("autres") else ""
        volets += C.fenetre_calcul(k, TITRES_CALCUL.get(k, k), sous, hyps, lignes, _detail(b), pied_ck)
    # la toile : une feuille par vue du moteur, sous son en-tête technique
    vues = vues_ecran(res, cas)
    # le statut de la NOTE (dès deux garde-corps) : le moins bon de ses éléments ; seul, le verdict le dit déjà
    statut = C.statut(C.pire_niveau(map(_niveau_cas, resultats))) if len(resultats) > 1 else ""
    # le dessin SUIT la rubrique qu'on ouvre : chaque rubrique nomme la vue qui la montre (celles qui existent)
    cles = {v["cle"] for v in vues}
    suit = {"gc": "elevation", "pf": "elevation", "ch": "coupe", "fx": "pied" if "pied" in cles else "elevation"}
    return {"resultat": html_res, "volets": volets, "vues": vues, "phrase": "", "statut_html": statut, "resume": resume,
            "donnees": arbre(etat, res, resultats, opt), "elements": elements(etat, resultats),
            "vues_rubriques": {k: v for k, v in suit.items() if v in cles}}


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
