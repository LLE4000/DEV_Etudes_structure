# -*- coding: utf-8 -*-
"""Le module « Poutres béton armé » du site : l'état d'une note (une ou plusieurs poutres, chacune avec ses sections),
les DONNÉES en arborescence (colonne de gauche : chaque poutre, et sous la poutre ouverte ses quatre rubriques), le
DESSIN cliquable de chaque section (au centre, avec son en-tête technique), les RÉSULTATS par section (colonne de
droite : un bloc par section, dont la liste de contrôle des dispositions constructives), le sélecteur d'armatures —
rendus en fragments HTML.

Le calcul est celui du moteur ``beton/poutre`` (extrait de l'écran Streamlit modules/poutre.py, dont il reproduit les
résultats — tests/test_poutre_moteur.py), complété des DISPOSITIONS CONSTRUCTIVES du ferraillage détaillé (lits
positionnés, cadres multiples, armatures latérales : ``beton/poutre/dispositions.py``). Ce fichier MET EN FORME : il ne
calcule rien ; il CHOISIT parmi ce que le moteur a nommé (la proposition d'armatures retient la plus petite section qui
tient ET se pose) et COMPOSE les phrases.

Les pièces du dessin et les lignes des données portent la MÊME clé (``s<i>.lit-inf-<j>``, ``s<i>.cadre-<k>``,
``s<i>.lat``, ``s<i>.efforts``, ``s<i>.beton``) : ``data-sel`` sur le dessin, ``data-cible`` dans les données. Un clic
sur l'une montre l'autre (js/compact.js). La SECTION COURANTE (celle qu'on règle à gauche) est celle du dessin et des
résultats à droite : chaque bloc porte ``data-section``, l'écran n'en montre qu'un (ou tous, vue « Toutes »).
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence

from beton import position as P
from beton.poutre import dispositions as DI
from beton.poutre import entree as EN
from beton.poutre import geometrie as G
from beton.poutre import moteur as MO
from beton.poutre import taux as TA

from . import commun as C
from . import coupe_ba as CB
from . import etabli_compact as E
from . import fiches as FI

# (lot DH, étape 4, K2.6 / reliquat 41 — décision du bureau du 19/12/2026) la référence de la méthode, telle que l'écran la
# dit : la méthode du bureau, reprise de l'écran des poutres validé — sans chemin de fichier ni numéro de version interne
# (« modules/poutre.py v2.40 (APP_VERSION 1.2.41) » reste la référence du moteur, ``MO.REFERENCE``, dans ses sorties)
REFERENCE_ECRAN = "calcul des poutres en béton armé du bureau, repris tel quel"

MODULE = "poutre"
PAGE = "poutre"
# un nom de poutre ou de section : NOM_MAX caractères au plus (il titre la note, les coupes, la fenêtre de calcul) — la
# borne des éléments du site (api_web/dalle.NOM_MAX, api_web/profil.NOM_MAX ; un test les lie) ; audit du 28/11/2026,
# F18 : un nom de 152 caractères recouvrait la date, la classe et l'état du titre de la planche
NOM_MAX = 60
# ce que le calcul ne vérifie pas, sous les blocs et dans la note : la phrase de la dalle coulée en place
# (E.NON_VERIFIEES_FLEXION), complétée de ce que la poutre ne fait pas non plus (audit du 28/11/2026, PF-14 : une
# poutre de rive tordue paraissait entièrement « Conforme »)
NON_VERIFIEES_POUTRE = "Non vérifiées : la flèche, la fissuration, la torsion, les ancrages et l'arrêt des barres."


# ------------------------------------------------------------------ l'état de la note : des poutres
def nouvel_etat() -> Dict:
    p = EN.nouvelle_poutre()
    p["nom"] = "V1"
    return {"version": VERSION, "poutres": [p], "actif": 0}


# l'état : 2 depuis le 13/11/2026 (lot 3, la règle de position commune, beton/position.py) — une note d'une version plus
# petite est relue avec son jeu de pose porté à 1 cm au moins et l'arrondi par défaut, et
# l'avis « regle » le dit une fois, à l'ouverture (CLE_AVIS, que ``resultat`` dit et retire)
VERSION = 2
CLE_AVIS = "avis_ouverture"
AVIS = {"regle": ("Note d'avant le 13/11/2026 : les lits sont désormais placés selon la règle du bureau — dessinés à "
                  "leur position réelle, calculés avec un jeu de pose (1 cm au moins) et un arrondi au 0,5 cm (Options). "
                  "A<sub>s,req</sub> peut différer de l'ancienne note.")}


def _jeu_du_bureau(p) -> Dict:
    """Une poutre d'une note d'avant : son jeu de pose relu par la règle (``P.jeu_note_d_avant`` : 1 cm au moins ; c'était
    le « jeu sous L1 », 0 par défaut). Une poutre illisible passe telle quelle : le moteur la refuse."""
    if not isinstance(p, dict):
        return p
    return dict(p, jeu_premier_lit=P.jeu_note_d_avant(p.get("jeu_premier_lit")))


ANCIEN_FICHIER = ("Cette note vient d'un ancien fichier « poutre_ba.json », que le site n'ouvre plus : "
                  "ses poutres sont à ressaisir dans une note neuve.")


def normaliser(etat: Dict) -> Dict:
    """L'état reçu de l'écran relu par le moteur ; une poutre illisible (fichier abîmé) lève une erreur claire. Une
    note d'avant (version < VERSION) : ``_jeu_du_bureau`` et l'avis « regle ». Une note née de l'import d'un ancien
    fichier « poutre_ba.json » et jamais ouverte depuis porte encore ce fichier ({"streamlit": …}) : le site ne le
    traduit plus (28/12/2026) — elle est REFUSÉE avec son message, jamais remplacée sans un mot par une note neuve."""
    poutres = etat.get("poutres") if isinstance(etat, dict) else None
    if not poutres:
        if isinstance(etat, dict) and isinstance(etat.get("streamlit"), dict):
            raise ValueError(ANCIEN_FICHIER)
        return nouvel_etat()
    version = etat.get("version")
    d_avant = not (isinstance(version, int) and not isinstance(version, bool) and version >= VERSION)
    out = {"version": VERSION, "poutres": [_noms_uniques(EN.normaliser(_jeu_du_bureau(p) if d_avant else p))
                                           for p in poutres]}
    if d_avant:
        out[CLE_AVIS] = "regle"
    out["actif"] = min(max(0, int(etat.get("actif", 0) or 0)), len(out["poutres"]) - 1)
    # les verrous (le cadenas, lot 4) : un booléen par poutre, relus strictement (seul « true » verrouille)
    lus = etat.get("verrous") if isinstance(etat.get("verrous"), list) else []
    _poser_verrous(out, [i < len(lus) and lus[i] is True for i in range(len(out["poutres"]))])
    # les fiches de la bibliothèque incluses dans la note (api_web/fiches.py) : relues strictement ; la clé reste
    # ABSENTE quand il n'y en a aucune (une note d'avant reste identique à l'octet)
    if etat.get("fiches"):
        out["fiches"] = FI.relire_toutes(etat["fiches"])
    return out


# ------------------------------------------------------------------ le VERROU d'une poutre (le cadenas des dalles, E15)
# Une poutre verrouillée se lit et ne se modifie pas : le cadenas de sa ligne (etabli_compact.arbre_compact, ``cadenas``)
# la verrouille et la déverrouille, comme une dalle (lot 4, 13/11/2026). Le verrou n'est pas une donnée du calcul, et le
# moteur refuse toute clé qu'il ne connaît pas (beton/poutre/entree.CLES_POUTRE) : il vit donc À CÔTÉ des poutres, dans
# ``etat["verrous"]`` — un booléen par poutre, tenu avec elles (ajouter, copier, supprimer) —, liste ABSENTE quand aucune
# n'est verrouillée (une note d'avant reste identique à l'octet).
def verrous(etat: Dict) -> List[bool]:
    """Le verrou de chaque poutre de la note (False pour une poutre que la liste ne couvre pas)."""
    v = etat.get("verrous") or []
    return [i < len(v) and v[i] is True for i in range(len(etat["poutres"]))]


def _poser_verrous(etat: Dict, v: List[bool]) -> None:
    if any(v):
        etat["verrous"] = [bool(x) for x in v]
    else:
        etat.pop("verrous", None)


def _verrouillee(etat: Dict) -> bool:
    return verrous(etat)[etat["actif"]]


def _noms_uniques(p: Dict) -> Dict:
    """Le site désigne une section par son NOM (le sélecteur d'armatures, la ligne gouvernante) : deux sections du
    même nom, ou une sans nom — possible dans un fichier .stab, pas à l'écran — prennent la première lettre libre."""
    pris: List[str] = []
    for s in p["sections"]:
        if not s["nom"].strip() or s["nom"] in pris:
            s["nom"] = EN.nom_section_suivant({"sections": [{"nom": n} for n in pris + [x["nom"] for x in p["sections"]]]})
        pris.append(s["nom"])
    return p


def _poutre(etat: Dict) -> Dict:
    return etat["poutres"][etat["actif"]]


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les poutres de la note : en ouvrir une, en ajouter, en copier une (``index`` ; sans : l'ouverte), en supprimer
    une (jamais la dernière). Une poutre ajoutée reprend les OPTIONS de la poutre ouverte (les clés de ``GABARIT`` : γs, les
    jeux, l'arrondi…), qui les tient du gabarit du bureau ou de la note ; ses dimensions, ses lits et ses efforts sont ceux
    d'une poutre neuve. (Audit du 23/12/2026, BETO-11 : elle repartait des options d'usine — au jeu de pose de 2 cm et à
    l'arrondi de 1 cm, la même poutre était à 100,1 % en V1 et à 98,2 % en V2, sans un mot.)"""
    ps = etat["poutres"]
    v = verrous(etat)                     # (les verrous suivent leurs poutres : la copie d'une poutre verrouillée l'est aussi)
    if action == "activer":
        etat["actif"] = min(max(0, int(index or 0)), len(ps) - 1)
    elif action == "ajouter":
        p, ouverte = EN.nouvelle_poutre(), _poutre(etat)
        p.update({k: copy.deepcopy(ouverte[k]) for k in dict.fromkeys(c.split("/")[0] for c in GABARIT) if k in ouverte})
        p["nom"] = f"V{len(ps) + 1}"
        ps.append(p)
        v.append(False)
        etat["actif"] = len(ps) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else min(max(0, int(index)), len(ps) - 1)
        p = copy.deepcopy(ps[i])
        p["nom"] = f"{p.get('nom') or 'Poutre'} (copie)"
        ps.insert(i + 1, p)
        v.insert(i + 1, v[i])
        etat["actif"] = i + 1
    elif action == "supprimer" and len(ps) > 1:
        i = min(max(0, int(index or 0)), len(ps) - 1)
        del ps[i]
        del v[i]
        if etat["actif"] > i or etat["actif"] >= len(ps):
            etat["actif"] = max(0, etat["actif"] - 1)
    _poser_verrous(etat, v)


# ------------------------------------------------------------------ la saisie
ENTIERS = {"n", "d", "fyk", "de", "a", "peau_d"}
# les champs « vide = automatique » (commun.num(..., auto=…)) : un champ vidé rend la valeur au calcul du module
AUTO = {"pos", "sh", "de", "a", "yG_inf", "yG_sup", "longueur"}
# les pas d'arrondi de l'axe de calcul (beton/position.ARRONDIS), en segments dans les options
ARRONDIS_TXT = C.ARRONDIS_TXT        # (commun : une source pour la poutre et les dalles)
TEXTES = {"nom", "beton", "type", "rep"}


def _entier(x: float):
    """Le nombre d'un champ ENTIER : entier, il part en entier ; avec une décimale, tel quel — le moteur le refuse en nommant
    le champ (audit du 23/12/2026, BETO-06 : « 2,5 » barres en devenaient 2, « 1,4 » latérale une, sans un mot)."""
    return int(x) if x == int(x) else x


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans la poutre ouverte. ``chemin`` : les clés (« sections », 0, « M_inf ») ; les boutons
    d'ajout, de copie et de retrait passent par le même chemin, terminé par « + » (ajouter ; pour les cadres, la valeur
    dit « etrier » ou « epingle »), « dup » (copier la section) ou « - » (retirer). Deux saisies composées :
    « …/etriers/<k>/plage » (les barres que le cadre entoure, « 2-4 » ; une seule barre pour une épingle ; vide : toute
    la largeur) et « …/justifs/<observation> » (la justification de l'ingénieur, {"texte", "empreinte"} ; null : la
    retirer). Le moteur relit la poutre : une valeur hors de son domaine est refusée avec un message, et la poutre reste
    intacte. Une saisie qui retire des barres au lit 1 inférieur ramène les cadres qui les entouraient sur les barres
    qui restent, et le dit."""
    if list(chemin) == ["verrou"]:
        # le cadenas de la ligne de la poutre (lot 4, comme les dalles) : la valeur qu'un clic pose
        lu = C.lire_bool(valeur)
        if lu is None:
            return f"Verrou : verrouillée ou non, pas « {valeur} »"
        v = verrous(etat)
        v[etat["actif"]] = lu
        _poser_verrous(etat, v)
        return None
    if _verrouillee(etat):
        return E.verrou_refus(E.POUTRE)
    p = _poutre(etat)
    avant = copy.deepcopy(p)
    chemin = [int(c) if isinstance(c, str) and c.lstrip("-").isdigit() and c != "-" else c for c in chemin]
    msg = _nom_refuse(p, chemin, valeur)
    if msg:
        return msg
    try:
        if chemin[-1] == "+":
            liste = _aller(p, chemin[:-1])
            if chemin[:-1] == ["sections"]:
                liste.append(EN.nouvelle_section(EN.nom_section_suivant(p)))
            elif chemin[-2] in ("inf", "sup"):
                if len(liste) >= EN.MAX_LITS:
                    return f"Au plus {EN.MAX_LITS} lits par face"
                # le lit ajouté reprend les barres du précédent, posé au-dessus (EC2 8.2(3)) : « un lit de plus »
                lit = {"n": liste[-1]["n"], "d": liste[-1]["d"]} if liste else dict(EN.LIT_DEFAUT)
                liste.append(lit)
            elif chemin[-2] == "etriers":
                s = _aller(p, chemin[:-2])
                liste.append(_nouvelle_ligne(s, "epingle" if valeur == "epingle" else "etrier"))
        elif chemin[-1] == "dup":
            liste = _aller(p, chemin[:-2])
            i = int(chemin[-2])
            s = copy.deepcopy(liste[i])
            s["nom"] = EN.nom_section_suivant(p)
            liste.insert(i + 1, s)
        elif chemin[-1] == "-":
            liste = _aller(p, chemin[:-2])
            if len(liste) <= 1:
                return "Il en faut au moins un"
            del liste[int(chemin[-2])]
        elif chemin[-1] == "plage":
            msg = _plage(p, chemin[:-1], valeur)
            if msg:
                return msg
        elif len(chemin) >= 2 and chemin[-2] == "justifs":
            s = _aller(p, chemin[:-2])
            js = dict(s.get("justifs") or {})
            if valeur in (None, "", {}):
                js.pop(str(chemin[-1]), None)
            elif isinstance(valeur, dict):
                js[str(chemin[-1])] = {"texte": str(valeur.get("texte") or ""), "empreinte": str(valeur.get("empreinte") or "")}
            else:
                return "Justification illisible"
            if js:
                s["justifs"] = js
            else:
                s.pop("justifs", None)
        elif chemin[0] == "taux" and len(chemin) == 2:
            msg = _regler_taux(p, chemin[1], valeur)
            if msg:
                return msg
        elif len(chemin) >= 2 and chemin[-2] == "laterales":
            s = _aller(p, chemin[:-2])
            lat = dict(s.get("laterales") or {})
            k = chemin[-1]
            x = C.lire_auto(valeur) if k == "n" else C.lire_nombre(valeur)
            if x is None and k != "n":
                return f"Nombre illisible : « {valeur} »"
            # le Ø affiché sans Ø imposé est celui des latérales automatiques (Options) : le réécrire ne l'impose pas
            if x is None or (k == "d" and "d" not in lat and x == int(p.get("peau_d") or EN.DEFAUTS_DETAIL["peau_d"])):
                lat.pop(k, None)
            else:
                lat[k] = _entier(x)
            if lat:
                s["laterales"] = lat
            else:
                s.pop("laterales", None)
        else:
            d = _aller(p, chemin[:-1])
            k = chemin[-1]
            if k in TEXTES:
                d[k] = str(valeur)
            elif k == "longueur" and isinstance(valeur, str) and valeur.strip() and C.lire_nombre(valeur) is None:
                return f"Longueur illisible : « {valeur.strip()[:40]} » — un nombre de mètres, ou vide si la section n'entre pas dans le taux de la poutre"
            elif k in AUTO:
                x = C.lire_auto(valeur)
                if x is None and k in ("yG_inf", "yG_sup"):
                    d[k] = None                     # la clé du module : null = calculé
                elif x is None:
                    d.pop(k, None)                  # une clé du détail : absente = automatique
                else:
                    d[k] = _entier(x) if k in ENTIERS else x
            else:
                x = C.lire_nombre(valeur)
                if x is None:
                    return f"Nombre illisible : « {valeur} »"
                d[k] = _entier(x) if k in ENTIERS else x
        ramenes = _cadres_sur_barres(p)
        etat["poutres"][etat["actif"]] = _noms_uniques(EN.normaliser(p))
    except ValueError as e:
        etat["poutres"][etat["actif"]] = avant
        return f"Saisie refusée : {_en_mots(str(e), avant)}"
    except (KeyError, IndexError, TypeError):
        # (une requête qui désigne un champ qui n'existe pas — « list index out of range » ne dit rien : audit du
        #  28/11/2026, F15 ; les mots de la dalle)
        etat["poutres"][etat["actif"]] = avant
        return f"Saisie refusée : champ introuvable « {'/'.join(map(str, chemin))} »"
    return ramenes


def _nom_refuse(p: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Le refus d'un NOM de poutre ou de section, avant toute écriture : plus de NOM_MAX caractères (il titre la note et
    les coupes : audit du 28/11/2026, F18), ou le nom d'une autre section (la saisie était corrigée sans un mot en la
    première lettre libre : F15)."""
    if not chemin or chemin[-1] != "nom" or len(chemin) not in (1, 3):
        return None
    t = str(valeur if valeur is not None else "").strip()
    if len(t) > NOM_MAX:
        return f"Nom : {NOM_MAX} caractères au plus ({len(t)} saisis) — il titre la note de calcul et les coupes"
    if len(chemin) == 3 and chemin[0] == "sections" and isinstance(chemin[1], int):
        autres = [s.get("nom") for k, s in enumerate(p.get("sections") or []) if k != chemin[1]]
        if t and t in autres:
            return f"Le nom « {t} » est déjà pris par une autre section de la poutre"
    return None


# les morceaux du chemin d'un champ refusé par le moteur (« sections[0].inf[1].n »), dits en mots (audit du 28/11/2026,
# F15 : « Saisie refusée : sections[0].inf[0].n : entier ≥ 1 attendu » parlait le langage du code)
CHAMPS = {"n": "nombre de barres", "d": "Ø", "pos": "position", "sh": "entraxe s_h", "de": "première barre entourée",
          "a": "dernière barre entourée", "type": "type", "M_inf": "M⁺", "M_sup": "M⁻", "V": "effort tranchant V",
          "pas": "espacement e des étriers", "yG_inf": "y_G imposé inférieur", "yG_sup": "y_G imposé supérieur",
          "nom": "nom", "longueur": "longueur", "b": "largeur b", "h": "hauteur h", "beton": "béton", "fyk": "acier",
          "gamma_s": "γs", "enrobage": "enrobage c", "jeu_premier_lit": "jeu de pose", "jeu_entre_lits": "jeu entre lits",
          "arrondi": "arrondi", "dg": "granulat d_g", "peau_d": "Ø des latérales automatiques",
          "peau_smax": "s_max des latérales automatiques"}


def _en_mots(msg: str, p: Dict) -> str:
    """Le message du moteur, son chemin technique (« sections[0].inf[0].n : ») dit en mots (« Section A · lit 1
    inférieur · nombre de barres : ») ; un message sans chemin passe tel quel."""
    m = re.match(r"^([A-Za-z_]+(?:\[\d+\])?(?:\.[A-Za-z_]+(?:\[\d+\])?)*) : (.*)$", msg, re.S)
    if not m:
        return msg
    morceaux = []
    for bout in m.group(1).split("."):
        nom, _, k = bout.partition("[")
        k = int(k[:-1]) if k else None
        if nom == "sections" and k is not None:
            secs = p.get("sections") or []
            morceaux.append(f"Section {secs[k]['nom'] if k < len(secs) and isinstance(secs[k], dict) else k + 1}")
        elif nom in ("inf", "sup") and k is not None:
            morceaux.append(f"lit {k + 1} {'inférieur' if nom == 'inf' else 'supérieur'}")
        elif nom == "etriers" and k is not None:
            morceaux.append(f"ligne d'étriers C{k + 1}")
        elif nom == "laterales":
            morceaux.append("latérales")
        elif nom == "taux":
            morceaux.append("taux d'armature")
        else:
            morceaux.append(CHAMPS.get(nom, nom))
    texte = " · ".join(morceaux)
    return f"{texte[0].upper()}{texte[1:]} : {m.group(2)}"


def _regler_taux(p: Dict, cle: str, valeur) -> Optional[str]:
    """L'option « Taux d'armature » (rubrique Options) : la case qui l'allume (« actif »), celle qui l'écrit aussi dans
    la note de calcul (« note », éteinte par défaut) et ses trois réglages. La clé
    « taux » de la poutre n'existe que si l'option est allumée ou qu'un réglage a quitté son défaut (le moteur la
    retire sinon : beton/poutre/entree._taux) ; une note où l'option n'a jamais servi reste donc la même, à l'octet."""
    tx = dict(p.get("taux") or {})
    if cle in ("actif", "note"):
        if not isinstance(valeur, bool):       # la case envoie vrai ou faux ; « false » (un texte) serait VRAI pour bool()
            return "Case illisible"
        tx[cle] = valeur
        if cle == "actif" and not valeur:
            tx.pop("note", None)               # rallumée, l'option repart sans la note : le taux n'y va que sur demande
    elif cle in TA.DEFAUTS:
        x = C.lire_nombre(valeur)
        if x is None:
            return f"Nombre illisible : « {valeur} »"
        tx[cle] = int(round(x)) if cle == "arrondi" and float(x).is_integer() else x
    else:
        return "Réglage inconnu"
    p["taux"] = tx
    return None


def _plage(p: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Les barres du lit 1 inférieur qu'une ligne d'effort tranchant entoure : « de-a » (un cadre, au moins deux
    barres), « k » (une épingle), vide (un cadre sur toute la largeur ; une épingle sur la barre du milieu). Jamais
    une barre qui n'existe pas : la saisie est refusée."""
    e = _aller(p, chemin)
    s = _aller(p, chemin[:-2])
    n1 = int(s["inf"][0]["n"])
    texte = str(valeur or "").strip()
    if not texte:
        e.pop("de", None)
        e.pop("a", None)
        return None
    try:
        morceaux = [int(x) for x in texte.replace("–", "-").split("-")]
    except ValueError:
        return f"Barres illisibles : « {texte} »"
    if any(not 1 <= m <= n1 for m in morceaux):
        return f"Le lit 1 inférieur compte {n1} barre{'s' if n1 > 1 else ''} : barres 1 à {n1}"
    if e["type"] == "epingle":
        e["de"] = morceaux[0]
        e.pop("a", None)
        return None
    if len(morceaux) != 2:
        return "Un cadre entoure une suite de barres : « de-à »"
    de, a = sorted(morceaux)
    if de == a:
        return "Un cadre entoure au moins deux barres (une seule : une épingle)"
    if de == 1 and a == n1:
        e.pop("de", None)
        e.pop("a", None)
    else:
        e["de"], e["a"] = de, a
    return None


def _cadres_sur_barres(p: Dict) -> Optional[str]:
    """Après une saisie : un cadre qui entourait une barre que le lit 1 inférieur n'a plus est ramené sur les barres qui
    restent (le dessin, la note et les dispositions disent alors la même chose que les données). Rend le message, s'il
    y a lieu."""
    dits = []
    for s in p.get("sections") or []:
        n1 = int(s["inf"][0]["n"])
        for k, e in enumerate(s.get("etriers") or []):
            touche = False
            for cle in ("de", "a"):
                if e.get(cle) is not None and int(e[cle]) > n1:
                    e[cle] = n1
                    touche = True
            if not touche:
                continue
            if e.get("type") == "epingle":
                dits.append(f"C{k + 1} : épingle ramenée sur la barre {e['de']}")
                continue
            de, a = int(e.get("de") or 1), int(e.get("a") or n1)
            if de >= a:
                de = max(1, a - 1)
            if (de == 1 and a == n1) or n1 < 2:
                e.pop("de", None)
                e.pop("a", None)
                dits.append(f"C{k + 1} : cadre ramené à toute la largeur")
            else:
                e["de"], e["a"] = de, a
                dits.append(f"C{k + 1} : cadre ramené aux barres {de} à {a}")
    if not dits:
        return None
    return f"Le lit 1 inférieur compte moins de barres — {' ; '.join(dits)}."


def _nouvelle_ligne(s: Dict, type_: str) -> Dict:
    """Une ligne d'effort tranchant de plus, placée là où on l'attend : une épingle sur la barre du milieu ; un 2ᵉ cadre
    à l'INTÉRIEUR du premier (il entoure les barres 2 à n − 1 du lit 1 inférieur, dès 4 barres) ; les suivants côte à
    côte (moitié gauche, puis moitié droite). Ø : celui de la première ligne. Les barres entourées se changent ensuite."""
    d = s["etriers"][0]["d"] if s["etriers"] else EN.ETRIER_DEFAUT["d"]
    n1 = s["inf"][0]["n"]
    if type_ == "epingle":
        return {"type": "epingle", "d": d}
    fermes = sum(1 for e in s["etriers"] if e["type"] == "etrier")
    if fermes == 0 or n1 < 3:
        return {"type": "etrier", "d": d}
    if fermes == 1 and n1 >= 4:
        return {"type": "etrier", "d": d, "de": 2, "a": n1 - 1}
    moitie = (n1 + 1) // 2
    return {"type": "etrier", "d": d, "de": 1, "a": moitie} if fermes % 2 else {"type": "etrier", "d": d, "de": n1 - moitie + 1, "a": n1}


def _aller(d, chemin: Sequence):
    for c in chemin:
        d = d[c]
    return d


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """Le sélecteur d'armatures : « inf-0 » (face inférieure de la section 0) reçoit la disposition « 3Ø20 » en un lit."""
    if _verrouillee(etat):
        # (le message de ``modifier`` : la saisie la refuse dans les mêmes mots — audit du 28/11/2026, F15)
        raise ValueError(E.verrou_refus(E.POUTRE))
    face, i = role.split("-")
    n, d = nom.split("Ø")
    p = _poutre(etat)
    p["sections"][int(i)][face] = [{"n": int(n), "d": int(d)}]
    _cadres_sur_barres(p)
    etat["poutres"][etat["actif"]] = EN.normaliser(p)


# ------------------------------------------------------------------ petits morceaux d'écran
def _cm(x: Optional[float]) -> str:
    return C.fr(x, 1) if x is not None else "—"


def _mm(x: Optional[float]) -> str:
    return C.fr(x, 0) if x is not None else "—"


def _items(dispo: Dict, face, lit, *cles) -> List[Dict]:
    return [it for it in dispo["items"] if it["face"] == face and it["lit"] == lit and it["cle"] in cles]


# l'état EFFECTIF d'une observation, en mots et en couleur (« v » : l'ambre « à examiner », jamais le vert des taux ;
# « j » : examinée et justifiée par l'ingénieur — une couleur à part, ni conforme ni en défaut)
ETATS_OBS = {DI.OK: ("p", "Conforme"), DI.WARN: ("v", "À examiner"), DI.NOK: ("r", "Non conforme"),
             DI.JUST: ("j", "Examinée — justifiée")}


def _pire(items: List[Dict]) -> Optional[str]:
    rang = {DI.OK: 0, DI.JUST: 0, DI.WARN: 1, DI.NOK: 2}
    e = max((it["etat_eff"] for it in items), key=lambda x: rang[x], default=None)
    return None if e in (None, DI.OK, DI.JUST) else e


def _point(etat: Optional[str]) -> str:
    """La pastille d'une ligne fermée qui porte un défaut (le détail dit lequel) : rien quand tout va bien."""
    if not etat:
        return ""
    niv, txt = ETATS_OBS[etat]
    return f'<span class="et-pt-e {niv}" title="{C.esc(txt)}"></span>'


# ------------------------------------------------------------------ les données : l'arborescence (colonne de gauche)
# les répartitions d'un lit : le nom, un pictogramme (les barres entre les montants de l'étrier) et ce que fait le mode
REPS = (("uniforme", "Uniforme", "Barres réparties entre les montants de l'étrier."),
        ("aligne", "Superposée", "Chaque barre au-dessus d'une barre de L1, les angles d'abord (EC2 8.2(3))."),
        ("entraxe", "Centrée", "Groupe centré dans la largeur, entraxe s<sub>h</sub> imposé."))
_PICTOS = {"uniforme": ((4, 10), (10, 10), (16, 10), (22, 10)),
           "aligne": ((4, 11), (10, 11), (16, 11), (22, 11), (4, 4.5), (22, 4.5)),
           "entraxe": ((9, 10), (13, 10), (17, 10))}


def _picto(mode: str) -> str:
    pts = "".join(f'<circle cx="{x}" cy="{y}" r="1.9"/>' for x, y in _PICTOS[mode])
    return (f'<svg class="et-pic" viewBox="0 0 26 14" aria-hidden="true"><path d="M1 1.5V12.5M25 1.5V12.5" stroke="currentColor" '
            f'stroke-width="1.1" fill="none" opacity=".45"/><g fill="currentColor">{pts}</g></svg>')


def _repartition(ch: List, rep: str, j: int) -> str:
    bt = "".join(f'<button type="button" class="{"on" if k == rep else ""}" data-chemin="{C._attr_chemin(ch + ["rep"])}" data-sorte="choix" '
                 f'data-valeur="{k}" title="{C.esc(aide.replace("<sub>", "").replace("</sub>", ""))}">{_picto(k)}<span>{t}</span></button>'
                 for k, t, aide in REPS if j > 0 or k != "aligne")
    aide = next(a for k, _, a in REPS if k == rep)
    return f'<div class="seg full et-rep">{bt}</div><div class="hint et-rep-a">{aide}</div>'


def _espacements(dispo: Dict, face: str, j: int) -> str:
    """Les espacements libres du lit, contrôlés : dans le lit (↔), avec le lit précédent (↕), la superposition."""
    out = []
    for it in _items(dispo, face, j, "lit", "entre_lits", "superposes", "cadre", "cadre_v"):
        niv, txt = ETATS_OBS[it["etat_eff"]]
        if it["cle"] == "lit":
            quoi = f"↔ libre entre barres <b>{_mm(it['libre'])}{C.NBSP}mm</b> {'≥' if it['libre'] >= it['mini'] else '&lt;'} {_mm(it['mini'])}"
        elif it["cle"] == "entre_lits":
            quoi = f"↕ libre avec L{j} <b>{_mm(it['libre'])}{C.NBSP}mm</b> {'≥' if it['libre'] >= it['mini'] else '&lt;'} {_mm(it['mini'])}"
        elif it["cle"] == "superposes":
            quoi = "barres non superposées à L" + str(j) + " (EC2 8.2(3))"
        elif it["cle"] == "cadre_v":
            quoi = "barres dans l'enrobage, hors de l'étrier"
        else:
            quoi = "barres hors de l'étrier"
        out.append(f'<div class="et-esp {niv}"><span class="et-pt-e {niv}"></span>{quoi}<span class="et-esp-t">{txt}</span></div>')
    return "".join(out)


def _lit(i: int, face: str, j: int, lit: Dict, n_lits: int, rs: Dict) -> str:
    """Un lit : la ligne courte (L1 · n · Ø · aire), puis son détail (répartition, position, espacements) — ouvert
    quand le lit est choisi, ici ou sur le dessin."""
    ch = ["sections", i, face, j]
    geo = rs["geometrie"][face]["lits"][j]
    lits = rs["geometrie"][face]["lits"]
    dispo = rs["dispositions"]
    cible = f"s{i}.lit-{face}-{j}"
    pire = _pire(_items(dispo, face, j, "lit", "entre_lits", "superposes", "cadre", "cadre_v"))
    # (la ligne dit n et Ø ; l'aire du lit est dans son détail, la section posée de la face au pied du groupe — « A_s
    #  posé », comme les dalles : E15, lot 4)
    tete = (f'<div class="et-l1"><button type="button" class="et-tag" data-deplier="1" title="Détail du lit">L{j + 1}</button>'
            f'{C.num(ch + ["n"], lit["n"], "", entier=True, mini=1)}'
            f'{C.choix(ch + ["d"], lit["d"], [(x, f"Ø{x}") for x in EN.DIAMETRES])}{_point(pire)}'
            f'<button type="button" class="et-dep" data-deplier="1" title="Répartition et espacements">{C.icon("chevron-down")}</button></div>')
    rep = lit.get("rep", "uniforme")
    det = _repartition(ch, rep, j)
    if rep == "entraxe":
        xs = geo["x"]
        pas = (xs[1] - xs[0]) if len(xs) > 1 else None
        det += C.ligne("s<sub>h</sub> entraxe", C.num(ch + ["sh"], lit.get("sh"), "cm", auto=f"auto · {_cm(pas)}" if pas else "auto"),
                       "", "Axe à axe des barres du lit, groupe centré dans la largeur.")
    if j == 0:
        det += C.ligne("e<sub>1</sub> position", C.num(ch + ["pos"], lit.get("pos"), "cm", auto=f"auto · {_cm(geo['reel'])}"), "",
                       "Du parement à l'axe du lit 1, là où il est posé (le dessin) ; vide : enrobage + Ø étrier + Ø/2. "
                       "Le calcul y ajoute le jeu de pose et arrondit (Options).")
    else:
        auto = geo["reel"] - lits[j - 1]["reel"]
        det += C.ligne(f"e<sub>v</sub> / L{j}", C.num(ch + ["pos"], lit.get("pos"), "cm", auto=f"auto · {_cm(auto)}"), "",
                       "Entraxe vertical, axe à axe depuis le lit précédent, là où il est posé ; vide : demi-Ø + jeu entre "
                       "lits + demi-Ø.")
    det += _espacements(dispo, face, j)
    det += (f'<div class="hint et-info">{lit["n"]} barre{"s" if lit["n"] > 1 else ""} Ø{lit["d"]} · '
            f'A<sub>s</sub> = {_mm(geo["As"])}{C.NBSP}mm²</div>')
    if n_lits > 1:
        det += E.retirer(ch + ["-"], "Retirer ce lit")
    return f'<div class="et-piece" data-cible="{cible}">{tete}<div class="et-det">{det}</div></div>'


TITRES_FACES = {"inf": "Armature inférieure", "sup": "Armature supérieure"}     # (les mots des dalles, DAL9 et E15)


def _face(i: int, face: str, s: Dict, rs: Dict) -> str:
    """Une FACE, comme une armature des dalles (E15, lot 4) : son titre, la section nécessaire et le bouton de la
    liste des armatures (le sélecteur : un lit qui tient) ; ses lits ; au pied « + Lit » et la section posée ; le
    centre de gravité imposé — seulement dès DEUX lits ou quand il est imposé : d'un lit seul, y_G est son axe, que le
    lit règle déjà (sa position)."""
    geo = rs["geometrie"][face]
    v = next(x for x in rs["verifications"] if x["cle"] == face)
    corps = "".join(_lit(i, face, j, lit, len(s[face]), rs) for j, lit in enumerate(s[face]))
    ajouter = E.plus(["sections", i, face, "+"], "1", "Lit") if len(s[face]) < EN.MAX_LITS else ""
    pose = E.as_pose(_mm(geo["As"]), "mm²", "La section des barres posées sur la face, tous les lits.")
    yg = ("" if len(s[face]) < 2 and s[f"yG_{face}"] is None else
          C.ligne("y<sub>G</sub> imposé", C.num(["sections", i, f"yG_{face}"], s[f"yG_{face}"], "cm", auto=f"auto · {_cm(geo['yG_calcule'])}"),
                  "", "Centre de gravité des lits de la face, mesuré depuis le parement. Vide : calculé (Σ A·e / Σ A) sur les "
                      "positions réelles des lits. L'imposer remplace le calcul dans d = h − y_G."))
    prop = E.bouton_liste(f"{face}-{i}", "les barres de la face (un lit)")
    return (f'<div class="et-grp"><div class="et-gh"><span class="t">{TITRES_FACES[face]}</span>{E.as_necessaire(_mm(v["valeur"]))}'
            f'{prop}</div>{corps}<div class="et-pied">{ajouter}{pose}</div>{yg}</div>')


def _barres(ch: List, e: Dict, cd: Dict, n1: int) -> str:
    """Le choix des barres entourées : les barres du lit 1 inférieur, la plage du cadre éclairée — un clic pose un bout
    (le plus proche), jamais sur une barre qui n'existe pas. « Toute la largeur » pour un cadre complet."""
    ep = e["type"] == "epingle"
    de, a = cd["de"], cd["a"]
    bt = "".join(f'<button type="button" class="b{" on" if de <= k <= a else ""}{" bout" if k in (de, a) else ""}" data-barre="{k}" '
                 f'title="Barre {k}">{k}</button>' for k in range(1, n1 + 1))
    tout = "" if ep else (f'<button type="button" class="et-large{" on" if cd["complet"] else ""}" data-plage-tout="1">'
                          f'Toute la largeur</button>')
    quoi = "Sur la barre" if ep else "Entoure les barres"
    return (f'<div class="row full et-plage"><label><span>{quoi}</span><span class="aide" title="Les barres du lit 1 inférieur ; un clic pose le bout le plus proche. '
            f'Sur le dessin, les poignées du cadre choisi glissent d\'une barre à l\'autre.">{C.icon("info")}</span></label>'
            f'<div class="et-barres" data-plage="{C._attr_chemin(ch + ["plage"])}" data-type="{e["type"]}" data-de="{de}" data-a="{a}" '
            f'data-n="{n1}">{bt}</div>{tout}</div>')


def _cadres(i: int, s: Dict, rs: Dict) -> str:
    geo = rs["geometrie"]["etriers"]
    dispo = rs["dispositions"]
    n1 = s["inf"][0]["n"]
    out = ""
    for k, (e, cd) in enumerate(zip(s["etriers"], geo["cadres"])):
        ch = ["sections", i, "etriers", k]
        ep = e["type"] == "epingle"
        obs = [it for it in dispo["items"] if it["id"] in (f"angles_cadre:{k}", f"epingle:{k}", f"position_cadre:{k}:de", f"position_cadre:{k}:a")]
        quoi = (f"épingle · barre {cd['de']}" if ep else ("toute la largeur" if cd["complet"] else f"barres {cd['de']}–{cd['a']}"))
        tete = (f'<div class="et-l1"><button type="button" class="et-tag c" data-deplier="1" title="Détail">C{k + 1}</button>'
                f'<span class="et-txt">Ø{e["d"]} · {cd["brins"]}{C.NBSP}brin{"s" if cd["brins"] > 1 else ""} · {quoi}</span>{_point(_pire(obs))}'
                f'<button type="button" class="et-dep" data-deplier="1" title="Barres entourées">{C.icon("chevron-down")}</button></div>')
        det = (C.ligne("Type", C.segments(ch + ["type"], e["type"], [("etrier", "Cadre · 2 brins"), ("epingle", "Épingle · 1 brin")]), full=True)
               + C.ligne("Ø", C.choix(ch + ["d"], e["d"], [(x, f"Ø{x}") for x in EN.DIAMETRES_ETRIERS]))
               + _barres(ch, e, cd, n1))
        if not ep:
            det += f'<div class="hint et-info">emprise {_cm(cd["x1"] - cd["x0"])}{C.NBSP}cm hors tout · {"cadre extérieur" if cd["complet"] else "cadre intérieur"}</div>'
        for it in obs:
            niv, txt = ETATS_OBS[it["etat_eff"]]
            det += f'<div class="et-esp {niv}"><span class="et-pt-e {niv}"></span>{_symboles(it["texte"].split(" : ", 1)[-1])}<span class="et-esp-t">{txt}</span></div>'
        if len(s["etriers"]) > 1:
            det += E.retirer(ch + ["-"], "Retirer cette ligne")
        out += f'<div class="et-piece" data-cible="s{i}.cadre-{k}">{tete}<div class="et-det">{det}</div></div>'
    pas = C.ligne("e espacement", C.num(["sections", i, "pas"], s["pas"], "cm"), "",
                  "Espacement LONGITUDINAL des cadres, le long de la poutre (le pas). La configuration de la section — combien "
                  "de cadres, lesquels entourent quelles barres — se règle ligne par ligne.")
    ajouts = (f'<div class="et-pied">{E.plus(["sections", i, "etriers", "+"], "etrier", "Cadre")}'
              f'{E.plus(["sections", i, "etriers", "+"], "epingle", "Épingle")}</div>')
    return (f'<div class="et-grp"><div class="et-gh"><span class="t">Étriers</span><span class="et-req">{geo["brins"]}{C.NBSP}brins · '
            f'A<sub>st</sub> <b>{_mm(geo["Ast"])}</b>{C.NBSP}mm²</span></div>{pas}{out}{ajouts}</div>')


def _laterales(i: int, s: Dict, rs: Dict) -> str:
    lat = rs["geometrie"]["laterales"]
    imp = s.get("laterales") or {}
    ch = ["sections", i, "laterales"]
    resume = ("aucune" if not lat["n"] else f"2 × {lat['n']}Ø{int(lat['d'])}") + (" · auto" if lat["auto"] else "")
    pire = _pire([x for x in rs["dispositions"]["items"] if x["cle"] == "laterales"])
    tete = (f'<div class="et-l1"><button type="button" class="et-tag l" data-deplier="1" title="Détail">LAT</button>'
            f'<span class="et-txt">Latérales · {resume}</span>{_point(pire)}'
            f'<button type="button" class="et-dep" data-deplier="1" title="Latérales">{C.icon("chevron-down")}</button></div>')
    regle = (f"Automatique : écart entre lits 1 de {_cm(lat['ecart'])}{C.NBSP}cm"
             + (f" &gt; s<sub>max</sub> = {C.nb(lat['s_max'])}{C.NBSP}cm" if lat["n"] else f" ≤ s<sub>max</sub> = {C.nb(lat['s_max'])}{C.NBSP}cm : aucune")
             if lat["auto"] else "Imposées")
    det = (C.ligne("n par face", C.num(ch + ["n"], imp.get("n"), "", entier=True, auto=f"auto · {lat['n']}"), "",
                   "Barres par face latérale ; vide : la règle automatique de la note PDF (armatures de peau).")
           + C.ligne("Ø", C.choix(ch + ["d"], int(lat["d"]), [(x, f"Ø{x}") for x in EN.DIAMETRES_LATERAUX]))
           + f'<div class="hint et-info">{regle} · dessin et note, hors calcul</div>')
    return f'<div class="et-grp et-grp-l"><div class="et-piece" data-cible="s{i}.lat">{tete}<div class="et-det">{det}</div></div></div>'


def _resume_section(s: Dict) -> str:
    fermes = [e for e in s["etriers"] if e["type"] == "etrier"]
    return f"{_detail_lits(s['inf'])} / {_detail_lits(s['sup'])} · {len(fermes)} cadre{'s' if len(fermes) > 1 else ''}"


def formulaire(etat: Dict, res: Optional[Dict] = None) -> str:
    """Les quatre rubriques de la poutre ouverte : 1 Poutre, 2 Sections et sollicitations, 3 Armatures (de la section
    courante), 4 Options. ``res`` : le calcul de la poutre ouverte (``MO.verifier``), refait s'il manque."""
    p = _poutre(etat)
    res = res or MO.verifier(p)
    if _verrouillee(etat):
        return _formulaire_verrouille(p, res)
    sym = E.symbole
    # « Caractéristiques », comme les dalles (E15, lot 4) : le nom se modifie dans la ligne de la poutre ; béton et
    # acier, puis les dimensions en SYMBOLES (b, h, c — le mot au survol)
    s1 = ('<div class="et-piece et-plat" data-cible="beton">'
          + C.ligne2(("Béton", C.choix(["beton"], p.get("beton"), [(k, k) for k in EN.classes_beton()]), ""),
                     ("Acier", C.choix(["fyk"], p.get("fyk"), [(n, f"B{n}") for n in EN.NUANCES]), ""))
          + C.ligne2((sym("b", "Largeur de la poutre"), C.num(["b"], p.get("b"), "cm"), ""),
                     (sym("h", "Hauteur de la poutre"), C.num(["h"], p.get("h"), "cm"), ""))
          + C.ligne(sym("c", "Enrobage"), C.num(["enrobage"], p.get("enrobage"), "cm"), "", "Du parement au nu de l'étrier.")
          + "</div>")
    seule = len(p["sections"]) == 1
    ta_on = _ta_actif(p)
    # les efforts d'une section en TABLEAU, comme les dalles (E15, lot 4) : M⁺ (la face inférieure tendue), M⁻ (la face
    # supérieure tendue), saisis sans signe, et V — les titres et leur survol : etabli_compact.entetes_moments
    tete = E.entetes_moments("Effort tranchant de la section.")
    cartes = "".join(E.carte_section(i, s["nom"], ["sections", i, "dup"], ["sections", i, "-"], seule,
                                     f'<div class="et-mom et-mom3">{tete}'
                                     f'{C.num(["sections", i, "M_inf"], s["M_inf"], "kN·m")}{C.num(["sections", i, "M_sup"], s["M_sup"], "kN·m")}'
                                     f'{C.num(["sections", i, "V"], s["V"], "kN")}</div>'
                                     + (_longueur(i, s) if ta_on else ""), copier_txt="Dupliquer la section")
                     for i, s in enumerate(p["sections"]))
    s2 = (f'<div class="et-secs">{cartes}</div>'
          + E.pied_sections("Valeurs de service (ELS), saisies sans signe. M⁺ tend la face inférieure (travée), M⁻ la face "
                            "supérieure (appui).", "ELS"))
    s3 = E.armatures([s["nom"] for s in p["sections"]],
                     [_face(i, "inf", s, res["sections"][i]) + _face(i, "sup", s, res["sections"][i]) + _cadres(i, s, res["sections"][i])
                      + _laterales(i, s, res["sections"][i]) for i, s in enumerate(p["sections"])])
    noms = " · ".join(C.esc(s["nom"]) for s in p["sections"][:3]) + (" …" if len(p["sections"]) > 3 else "")
    resumes3 = "".join(f'<span class="et-r3" data-section="{i}">{C.esc(_resume_section(s))}</span>' for i, s in enumerate(p["sections"]))
    return (C.section(1, "Caractéristiques", f"{C.esc(p['beton'])} · B{p['fyk']} · c = {C.nb(p['enrobage'])} cm", s1, True, "pt")
            + C.section(2, "Sections et sollicitations", noms, s2, False, "so")
            + C.section(3, "Armatures", resumes3, s3, False, "arm")
            + C.section(4, "Options", E.resume_options(p["gamma_s"], p["jeu_premier_lit"], p.get("arrondi", P.ARRONDI)), _options(p),
                        False, "op", secondaire=True))


def _formulaire_verrouille(p: Dict, res: Dict) -> str:
    """Une poutre verrouillée : ses données en lecture seule, comme une dalle (lot 4) ; le cadenas de la ligne de la
    poutre la déverrouille."""
    L = E.lecture
    s1 = (C.aide(E.verrou_aide(E.POUTRE))
          + L("béton, acier", f"{C.esc(p['beton'])} · B{p['fyk']}")
          + L("", f"{C.nb(p['b'])} cm", "b") + L("", f"{C.nb(p['h'])} cm", "h") + L("", f"{C.nb(p['enrobage'])} cm", "c"))
    s2 = ""
    for s, rs in zip(p["sections"], res["sections"]):
        geo = rs["geometrie"]
        s2 += (f'<div class="grp">Section {C.esc(s["nom"])}</div>'
               + L("moments (kN·m)", f"M<sup>+</sup> {C.nb(s['M_inf'])} · M<sup>−</sup> {C.nb(s['M_sup'])}")
               + L("effort tranchant", f"{C.nb(s['V'])} kN", "V")
               + L(TITRES_FACES["inf"].lower(), C.esc(geo["inf"]["libelle"]))
               + L(TITRES_FACES["sup"].lower(), C.esc(geo["sup"]["libelle"]))
               + L("étriers", C.esc(_resume_etriers(geo))))
    return (C.section(1, f"Caractéristiques {C.icon('lock')}", "verrouillée", s1, True, "pt")
            + C.section(2, "Sections et armatures", f"{len(p['sections'])} section(s)", s2, False, "sl"))


def arbre(etat: Dict, res: Optional[Dict] = None, niveaux: Optional[List[str]] = None) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que les dalles — demande de
    l'ingénieur du 09/11/2026) : la ligne de la poutre ouverte (son nom, qu'un clic modifie ; la liste des poutres
    « nom · b × h cm », un cadenas si elle est verrouillée, et « Ajouter une poutre » ; à droite le cadenas, copier,
    supprimer — lot 4, comme les dalles), posée par l'écran dans l'en-tête du panneau, puis ses quatre rubriques.
    ``niveaux`` (un par poutre, ceux du résultat : ``_niveau_note``) : l'état de chaque poutre, dit par la couleur de
    son nom."""
    v = verrous(etat)
    elements = [(p.get("nom") or f"Poutre {i + 1}", f"· {C.nb(p['b'])} × {C.nb(p['h'])} cm", v[i])
                for i, p in enumerate(etat["poutres"])]
    return E.arbre(E.POUTRE, elements, etat["actif"], formulaire(etat, res), "poutre", compact=True, cadenas=True, niveaux=niveaux)


def _ta_actif(p: Dict) -> bool:
    return bool((p.get("taux") or {}).get("actif"))


def _longueur(i: int, s: Dict) -> str:
    """La longueur de poutre qu'une section représente (m) — montrée quand l'option « Taux d'armature » est allumée ;
    vide : la section n'entre pas dans le taux de la poutre."""
    return ('<div class="pt-lg"><label><span>Longueur</span>'
            f'<span class="aide" title="La longueur de poutre que cette section représente : elle pondère le taux d\'armature de la poutre. Vide : la section n\'y entre pas.">{C.icon("info")}</span></label>'
            f'{C.num(["sections", i, "longueur"], s.get("longueur"), "m", auto="sans")}</div>')


# ------------------------------------------------------------------ le gabarit du bureau (lot 6, 14/11/2026)
# Les OPTIONS d'une poutre que le gabarit du bureau fixe (page « Paramètres », api_web/gabarit.py) : celles de la
# rubrique Options — les jeux, l'arrondi, γs, le granulat, les armatures de peau, l'option « Taux d'armature ». Une note
# NEUVE les reçoit (sa première poutre) ; une poutre ajoutée reprend celles de la poutre ouverte (``gerer_elements``) ;
# une note existante ne bouge jamais.
GABARIT = ("jeu_premier_lit", "jeu_entre_lits", "arrondi", "gamma_s", "dg", "peau_d", "peau_smax",
           "taux/actif", "taux/note", "taux/majoration", "taux/retour", "taux/arrondi")


def lire_gabarit(etat: Dict) -> Dict:
    """Les valeurs des options du gabarit dans la note (sa poutre ouverte)."""
    p = _poutre(etat)
    r = TA.reglages(p.get("taux"))
    return {"jeu_premier_lit": p["jeu_premier_lit"], "jeu_entre_lits": p["jeu_entre_lits"], "arrondi": p.get("arrondi", P.ARRONDI),
            "gamma_s": p["gamma_s"], "dg": float(p.get("dg") or EN.DEFAUTS_DETAIL["dg"]),
            "peau_d": int(p.get("peau_d") or EN.DEFAUTS_DETAIL["peau_d"]),
            "peau_smax": float(p.get("peau_smax") or EN.DEFAUTS_DETAIL["peau_smax"]),
            "taux/actif": _ta_actif(p), "taux/note": bool((p.get("taux") or {}).get("note")),
            "taux/majoration": r["majoration"], "taux/retour": r["retour"], "taux/arrondi": r["arrondi"]}


def options_gabarit(etat: Dict) -> str:
    """La rubrique Options telle que la page « Paramètres » la montre : celle de la poutre ouverte de la note."""
    return _options(_poutre(etat))


def _options_taux(p: Dict) -> str:
    """L'option « Taux d'armature » : la case, et — allumée — la case « dans la note de calcul » (éteinte par défaut :
    le taux reste à l'écran, la note ne le donne pas) puis ses trois réglages. Les deux cases de l'écran Streamlit
    (« Afficher », « Envoyer dans la note de calcul »)."""
    r = TA.reglages(p.get("taux"))
    dans_note = bool((p.get("taux") or {}).get("note"))
    case = C.case(["taux", "actif"], _ta_actif(p), "Taux d'armature (kg/m³)")
    if not _ta_actif(p):
        return f'<div class="row full pt-ta">{case}</div>'
    return (f'<div class="row full pt-ta">{case}<span class="hint">Au mètre courant, par section ; donner une longueur à chaque '
            f'section (rubrique 2) pour le taux de la poutre.</span>'
            f'{C.case(["taux", "note"], dans_note, "Écrire le taux dans la note de calcul")}'
            f'<span class="hint">{"La note PDF donne le taux de la poutre." if dans_note else "La note PDF ne donne pas le taux : il reste à l’écran."}</span></div>'
            + C.ligne2(("Majoration", C.num(["taux", "majoration"], r["majoration"], "%"),
                        "Chutes, ligatures, recouvrements et ancrages : ajoutés forfaitairement à la masse d'acier."),
                       ("Retour étrier", C.num(["taux", "retour"], r["retour"], "cm"),
                        "Le retour d'un cadre ou d'une épingle, compté deux fois par pièce."))
            + C.ligne("Arrondi supérieur", C.num(["taux", "arrondi"], r["arrondi"], "kg/m³", entier=True), "",
                      "Le taux s'arrondit au multiple supérieur de cette valeur."))


def _options(p: Dict) -> str:
    L = C.ligne
    dg = float(p.get("dg") or EN.DEFAUTS_DETAIL["dg"])
    # le jour libre entre deux lits Ø16 (le cas courant) : le jeu entre lits lui-même (beton/position.py : les lits sont
    # posés l'un sur l'autre à ce jour près, sans arrondi)
    libre16 = float(p["jeu_entre_lits"]) * 10.0
    smin16 = DI.s_min(16, 16, dg)
    alerte = (f'<div class="et-avert r"><b>Jeu entre lits insuffisant</b> : deux lits Ø16 gardent {_mm(libre16)}{C.NBSP}mm libres, '
              f'sous le minimum de l\'EC2 8.2(2) ({_mm(smin16)}{C.NBSP}mm) — non conforme. Porter ce jeu à '
              f'{C.nb(smin16 / 10.0)}{C.NBSP}cm, ou imposer l\'entraxe vertical des lits.</div>'
              if libre16 < smin16 - 1e-9 else "")
    return (E.ligne_methode(REFERENCE_ECRAN)          # (la ligne des dalles : la référence du moteur au survol, E15)
            + C.ligne2(("Jeu de pose", C.num(["jeu_premier_lit"], p.get("jeu_premier_lit"), "cm"),
                        "La tolérance de pose des barres : le calcul compte chaque lit plus loin du parement que dessiné, "
                        "de ce jeu (« 3 + 1 + 0,8 + 1 (jeu) = 5,8 → 6,0 cm »). Le dessin les montre à leur position réelle."),
                       ("Jeu entre lits", C.num(["jeu_entre_lits"], p.get("jeu_entre_lits"), "cm"),
                        "Le jour libre entre deux lits, d'une barre à l'autre."))
            + C.ligne("Arrondi", C.segments(["arrondi"], p.get("arrondi", P.ARRONDI), ARRONDIS_TXT),
                      aide="Le pas auquel l'axe de calcul d'un lit est arrondi, vers l'intérieur (plus loin du parement), "
                           "une fois, à la fin : 5,8 → 6,0 cm au pas de 0,5 cm.", full=True)
            + alerte
            # (audit du 28/11/2026, PF-01 et F6 : les bornes du moteur — celles de l'écran Streamlit — et le mot « ELS » de
            #  la note : les moments sont des valeurs de service, ce n'est pas le γs = 1,15 de l'ELU)
            + C.ligne2(("γ<sub>s</sub> acier ELS", C.num(["gamma_s"], p.get("gamma_s"), "", mini=EN.GAMMA_S_MIN, maxi=EN.GAMMA_S_MAX),
                        f"Coefficient acier ELS de la méthode du bureau (moments de service) : f_yd = f_yk / γ_s, de "
                        f"{C.nb(EN.GAMMA_S_MIN)} à {C.nb(EN.GAMMA_S_MAX)}."),
                       ("d<sub>g</sub> granulat", C.num(["dg"], dg, "mm"),
                        "Le plus gros granulat : espacement libre minimal EC2 8.2(2) = max(Ø ; d_g + 5 mm ; 20 mm)."))
            + C.ligne2(("Peau auto Ø", C.choix(["peau_d"], int(p.get("peau_d") or EN.DEFAUTS_DETAIL["peau_d"]),
                                                [(x, f"Ø{x}") for x in EN.DIAMETRES_LATERAUX]),
                        "Le Ø des armatures latérales (de peau) automatiques."),
                       ("Peau s<sub>max</sub>", C.num(["peau_smax"], p.get("peau_smax") or EN.DEFAUTS_DETAIL["peau_smax"], "cm"),
                        "Au-delà de cet écart entre les lits 1, des barres latérales (de peau) sont ajoutées (règle de la note PDF)."))
            + _options_taux(p))


def _detail_lits(lits: List[Dict]) -> str:
    return " + ".join(f"{lit['n']}Ø{lit['d']}" for lit in lits)


# ------------------------------------------------------------------ le résultat
MOTIFS = {"hauteur_insuffisante": "hauteur insuffisante", "acier_insuffisant": "acier insuffisant",
          "acier_excessif": "acier excessif (A<sub>s</sub> > A<sub>s,max</sub>)", "d_utile_negatif": "hauteur utile négative",
          "barres_inclinees": "barres inclinées nécessaires", "cisaillement_excessif": "cisaillement excessif",
          "pas_trop_grand": "pas trop grand"}
# les noms courts des lignes du résultat (les titres complets du module restent dans le détail du calcul)
# (« Armature inférieure », « Armature supérieure » : les mots des dalles, DAL9 et E15 — lot 4, 13/11/2026)
COURTS = {"hauteur": "Hauteur", "inf": "Armature inférieure", "sup": "Armature supérieure", "tau": "Effort tranchant",
          "pas": "Espacement des étriers"}
# ce que dit la bande de τ atteinte : jamais « pas besoin d'étriers » à côté d'une ligne qui vérifie les étriers posés —
# ni « étriers de calcul non requis » : en bande I aussi, la ligne suivante vérifie le pas au s_th de la méthode (audit du
# 28/11/2026, F10) ; en bande IV, la méthode NOMME les barres inclinées et ne les dimensionne pas (POUTRE_MOTEUR.md § 6 :
# F2, PF-09 — la note de calcul dit les mêmes mots, api_web/note_poutre.py)
BESOINS = {"pas_d_etriers": "bande I (τ ≤ τ<sub>adm,I</sub>) : étriers vérifiés au pas s<sub>th</sub> et au minimum ρ<sub>w</sub>",
           "etriers": "étriers de calcul requis",
           "barres_inclinees_et_etriers": "barres inclinées et étriers (barres inclinées non dimensionnées par la méthode)",
           "inacceptable": "section insuffisante"}
# … et sa forme courte, à côté du nom de la vérification (la ligne 1 du résultat)
BESOINS_COURTS = {"pas_d_etriers": "bande I", "etriers": "étriers requis",
                  "barres_inclinees_et_etriers": "barres inclinées + étriers", "inacceptable": "section insuffisante"}
CRITERES = {"hauteur": "h<sub>min</sub> = h<sub>u,min</sub> + y<sub>G</sub> ≤ h",
            "inf": "A<sub>s,néc</sub> = max(A<sub>s,req</sub> ; A<sub>s,min</sub>) ≤ A<sub>s</sub> ≤ A<sub>s,max</sub>",
            "sup": "A<sub>s,néc</sub> = max(A<sub>s,req</sub> ; A<sub>s,min</sub>) ≤ A<sub>s</sub> ≤ A<sub>s,max</sub>",
            "tau": "τ = V / (0,75·b·h) ≤ τ<sub>adm</sub> (bandes I, II, IV du béton)",
            "pas": "e ≤ s<sub>lim</sub> = min(s<sub>th</sub> ; s<sub>max</sub>)"}


def _niv(v: Dict) -> str:
    """La couleur d'une vérification : le taux du moteur, et rouge dès que le module la déclare non conforme
    (acier excessif, hauteur utile négative…) même sous 100 % ; l'ambre « à vérifier » quand il la déclare « warn »
    (τ en bande IV : barres inclinées requises) — jamais le vert d'un taux qui redescend à chaque bande (audit du
    28/11/2026, PF-10 et F5 : 66 % vert pâle à V = 200 kN, après 99 % à V = 150 kN)."""
    if v.get("etat") == MO.NOK:
        return "r"
    return "v" if v.get("etat") == MO.WARN else C.niveau(v["taux"])


def _etat_bloc(rs: Dict):
    """L'état d'une SECTION, la couleur de l'en-tête de son bloc : NON CONFORME d'abord — une non-conformité trouvée
    sans aucun effort (barres trop serrées, acier excessif) n'est jamais cachée par « Données incomplètes » ; puis
    « Données incomplètes » sans aucun effort (ses vérifications passent toutes et ne disent rien) ; sinon à vérifier
    (une observation à examiner), ou conforme — avec le nombre d'observations justifiées par l'ingénieur, s'il y en a."""
    if rs["statut_complet"] == MO.NOK:
        return "nok", "Non conforme"
    if not rs["sollicitee"]:
        return "inc", "Données incomplètes"
    if rs["statut_complet"] == MO.WARN:
        return "warn", "À vérifier"
    nj = rs["dispositions"]["compte"].get(DI.JUST, 0)
    return "ok", "Conforme" + (f" · {nj} justification{'s' if nj > 1 else ''}" if nj else "")


def _n(x: Optional[float], unite: str = "") -> str:
    """Un RÉSULTAT écrit avec la précision d'usage : mm² entiers, cm au millimètre, contraintes au centième."""
    if x is None:
        return "—"
    nd = {"mm²": 0, "cm": 1, "N/mm²": 2, "kN": 1, "kN·m": 1}.get(unite)
    if nd is None:
        a = abs(x)
        nd = 0 if a >= 1000 else (1 if a >= 10 else 2)
    return C.fr(x, nd)


def _e(x: Optional[float]) -> str:
    """Un EFFORT SAISI (M, V de la section) dans une formule : tel que saisi, sans séparateur de milliers comme les
    autres valeurs de la ligne (``C.nb`` : « 120,125 × 10⁶ », jamais « 120,1 » — lot DH, étape 4, K5.3c)."""
    return "—" if x is None else C.nb(x, 3)


def _v(x: Optional[float]) -> str:
    """Une DONNÉE d'une formule (effort, dimension, coefficient) écrite sans la dénaturer : 12,96 reste 12,96,
    0,1709 reste 0,1709, 200 reste 200 ; seules les grandeurs calculées longues (f_yd = 333,33…) sont arrondies."""
    if x is None:
        return "—"
    a = abs(x)
    if a >= 100:
        return C.nb(round(x, 1), 1)
    if a >= 10:
        return C.nb(round(x, 2), 2)
    return C.nb(round(x, 4), 4)


def _formule(f: Dict) -> Dict:
    """Une formule du moteur → les morceaux « symbole = expression = valeurs = résultat » du détail."""
    t = {x["symbole"]: x["valeur"] for x in f["termes"]}
    u = f["unite"]
    r = _n(f["resultat"], u) + (f" {u}" if u else "")
    k = f["cle"]
    if k == "e":
        ligne = C.fx_axe(f)                       # la ligne de l'axe, la même que la dalle (règle du 13/11/2026)
        return dict(ligne, res=ligne["res"] + ("" if f.get("auto", True) else " · position imposée"))
    if k == "d":
        parts = ["d", "h − y_G", f"{_v(t['h'])} − {_v(t['yG'])}"]
    elif k == "hu_min":
        parts = ["h_u,min", "√(M·10⁶ / (α_b·b·μ)) / 10", f"√({_e(t['M'])} × 10⁶ / ({_v(t['alpha_b'])} × {_v(t['b'])} × {_v(t['mu'])})) / 10"]
    elif k == "h_min":
        # (écrite comme la ligne du résultat et comme la dalle : « 38,8 + 6 », E15)
        parts = ["h_min", "h_u,min + y_G", f"{_n(t['hu_min'], 'cm')} + {E.cm_calcule(t['yG'])}"]
    elif k == "As_req":
        parts = ["A_s,req", "M·10⁶ / (f_yd·0,9·d)", f"{_e(t['M'])} × 10⁶ / ({_v(t['fyd'])} × 0,9 × {_v(t['d'] * 10)})"]
    elif k == "As_min_ec":
        parts = ["A_s,min,EC", "0,26·f_ctm / f_yk·b·h", f"0,26 × {_v(t['fctm'])} / {_v(t['fyk'])} × {_v(t['b'])} × {_v(t['h'])}"]
    elif k == "As_min_plancher":
        parts = ["A_s,min,pl", "0,0013·b·h", f"0,0013 × {_v(t['b'])} × {_v(t['h'])}"]
    elif k == "As_min_opposee":
        parts = ["A_s,min,opp", "0,25·A_s,req,opp", f"0,25 × {_n(t['As_req_opp'], 'mm²')}"]
    elif k == "As_min":
        parts = ["A_s,min", "max(A_s,min,EC ; A_s,min,pl ; A_s,min,opp)",
                 f"max({_n(t['As_min_ec'], 'mm²')} ; {_n(t['As_min_plancher'], 'mm²')} ; {_n(t['As_min_opposee'], 'mm²')})"]
    elif k == "besoin":
        parts = ["A_s,nécessaire", "max(A_s,req ; A_s,min)", f"max({_n(t['As_req'], 'mm²')} ; {_n(t['As_min'], 'mm²')})"]
    elif k == "As_max":
        parts = ["A_s,max", "0,04·b·h", f"0,04 × {_v(t['b'])} × {_v(t['h'])}"]
    elif k == "tau":
        parts = ["τ", "V·10³ / (0,75·b·h)", f"{_e(t['V'])} × 10³ / (0,75 × {_v(t['b'])} × {_v(t['h'])})"]
    elif k == "tau_lim":
        parts = ["τ_adm", "k·f_ck,cube / 1,05", f"{C.nb(t['k'])} × {_v(t['fck_cube'])} / 1,05"]
    elif k == "s_th":
        parts = ["s_th", "A_st·f_yd·d / (V·10³)", f"{_v(t['Ast'])} × {_v(t['fyd'])} × {_v(t['d'])} / ({_e(t['V'])} × 10³)"]
    elif k == "s_max":
        parts = ["s_max", "min(0,75·d ; 30 cm)", f"min(0,75 × {_v(t['d'])} ; {_v(t['plafond'])})"]
    elif k == "s_lim":
        parts = ["s_lim", "min(s_th ; s_max)", f"min({_v(t['s_th'])} ; {_v(t['s_max'])})"]
    else:                                                        # pragma: no cover — une formule nouvelle du moteur
        parts = [k, " · ".join(f"{s} = {_n(v)}" for s, v in t.items())]
    if f.get("resultat_tronque") is not None and k in ("s_th", "s_max", "s_lim"):
        # s_th, s_max et s_lim TRONQUÉS au mm inférieur, comme la note de calcul (POUTRE_MOTEUR.md § 3.7 : recopiables
        # sans changer le verdict) — audit du 28/11/2026, PF-12 : l'écran écrivait s_th = 15,1 cm, la note 15,0 cm
        r = _n(f["resultat_tronque"], u) + f" {u}"
    return {"parts": parts, "res": r, "niveau": ""}


def _pas_et_limite(pas: float, lim: float):
    """Le pas choisi (arrondi) et s_lim (tronqué) écrits avec assez de décimales (1 à 3) pour que les chiffres écrits
    disent le verdict — la règle de la note (``ndc_pdf.data.pas_et_limite`` : une copie, liée par
    tests/test_audit_poutre.py ; le paquet de la note n'est chargé qu'à la demande dans le navigateur, l'écran ne peut
    pas l'importer). Audit du 28/11/2026, F12 : « e = 15,1 ≤ s_lim = 15,0 cm »."""
    ok = pas <= lim
    for nd in (1, 2, 3):
        p_, l_ = round(pas, nd), math.floor(lim * 10 ** nd) / 10 ** nd
        if (p_ <= l_) == ok:
            return C.fr(p_, nd), C.fr(l_, nd)
    return C.fr(pas, 3), C.fr(math.floor(lim * 1e3) / 1e3, 3)


def _rond(e_txt: str) -> str:
    """Le pas e est une saisie, ou un pas rond choisi : « 30 », comme le résumé des étriers (« Ø10 · e = 30 cm »), jamais « 30,0 »."""
    return e_txt.rstrip("0").rstrip(",") if "," in e_txt else e_txt


def _limite_pas(s: Dict) -> str:
    """Ce qui fixe s_lim : le calcul (s_th) ou la limite constructive (s_max)."""
    g = s["grandeurs"]
    return "s<sub>max</sub>" if g["s_max"] <= g["s_th"] else "s<sub>th</sub>"


def _egal(a: str, b: str) -> str:
    """« a = b » sans retour à la ligne (espaces insécables), comme la dalle : une comparaison se coupe à son signe."""
    return f"{a}{C.NBSP}={C.NBSP}{b}"


def _comparaison(v: Dict, s: Dict) -> str:
    """La ligne 2 d'une vérification : la valeur calculée et sa limite, nommées, en clair — avec les MOTS des dalles
    (E15, lot 4 : etabli_compact.valeur_hauteur, comparaison_acier, acier_excessif) : « h_min = 38,8 + 6 = 44,8 cm > h =
    40 cm », « A_s,néc = 588 > A_s = 402 mm² », « τ = 0,67 N/mm² ≤ τ_adm,II = 1,13 N/mm² »."""
    g, N = s["grandeurs"], C.NBSP
    k = v["cle"]
    le = "≤" if v["taux"] <= 1 else "&gt;"
    if k == "hauteur":
        h = C.nb(v["limite"])
        return f"{E.valeur_hauteur(v)} {le} {_egal('h', h + N + 'cm')}"
    if k in ("inf", "sup"):
        if v.get("etat") == MO.NOK and v["taux"] <= 1 and "acier_excessif" in v.get("motifs", []):
            return E.acier_excessif(_n(v["limite"], "mm²"), _n(v["As_max"], "mm²"))
        return E.comparaison_acier(_n(v["valeur"], "mm²"), _n(v["limite"], "mm²"), v["taux"] > 1)
    if k == "tau":
        tau, adm = _n(v["valeur"], "N/mm²"), _n(v["limite"], "N/mm²")
        bande = C.esc(v.get("bande") or "")
        return f"{_egal('τ', tau + N + 'N/mm²')} {le} {_egal(f'τ<sub>adm,{bande}</sub>', adm + N + 'N/mm²')}"
    e_txt, s_txt = _pas_et_limite(v["valeur"], v["limite"])
    return f"e = {_rond(e_txt)} {le} s<sub>lim</sub> = {s_txt}{C.NBSP}cm ({_limite_pas(s)})"


def _piece_verif(v: Dict, s: Dict) -> str:
    """Ce que la ligne 1 d'une vérification nomme à côté de son titre : les barres posées (en TEXTE — elles se
    choisissent à gauche, rubrique « Armatures », jamais dans les résultats : E15, lot 4), la bande de τ et ce qu'elle
    demande, les brins des étriers."""
    if v["cle"] in ("inf", "sup"):
        return C.esc(s["geometrie"][v["cle"]]["libelle"])
    if v["cle"] == "tau":
        return BESOINS_COURTS.get(v.get("besoin"), "")
    if v["cle"] == "pas":
        n = s["geometrie"]["etriers"]["brins"]
        return f"{n}{C.NBSP}brin{'s' if n > 1 else ''}"
    return ""


def _piece(v: Dict, s: Dict) -> str:
    geo = s["geometrie"]
    if v["cle"] == "hauteur":
        return f"{C.nb(geo['b'])} × {C.nb(geo['h'])} cm"
    if v["cle"] in ("inf", "sup"):
        return f"{geo[v['cle']]['libelle']} · {C.fr(geo[v['cle']]['As'], 0)} mm²"
    if v["cle"] == "tau":
        return f"V = {C.nb(s['V'])} kN"
    return f"{geo['etriers']['resume']} · e = {C.nb(geo['etriers']['pas'])} cm"


def _ligne_tableau(v: Dict, s: Dict, gov: bool) -> Dict:
    g = s["grandeurs"]
    k = v["cle"]
    if k == "hauteur":
        f, val, lim = "h<sub>min</sub> = h<sub>u,min</sub> + y<sub>G</sub> ≤ h", E.valeur_hauteur(v), _egal("h", f"{C.nb(v['limite'])}{C.NBSP}cm")
    elif k in ("inf", "sup"):
        # (les mots des dalles, E15 : la section nécessaire, la section posée A_s)
        f, val, lim = ("max(A<sub>s,req</sub> ; A<sub>s,min</sub>) ≤ A<sub>s</sub> ≤ A<sub>s,max</sub>", _egal("A<sub>s,néc</sub>", f"{_n(v['valeur'], 'mm²')}{C.NBSP}mm²"),
                       _egal("A<sub>s</sub>", f"{_n(v['limite'], 'mm²')}{C.NBSP}mm²"))
    elif k == "tau":
        f = "τ = V / (0,75·b·h) ≤ τ<sub>adm</sub>"
        val, lim = f"τ = {_n(v['valeur'])} N/mm²", f"τ<sub>adm,{C.esc(v.get('bande') or '')}</sub> = {_n(v['limite'])} N/mm²"
    else:
        e_txt, s_txt = _pas_et_limite(v["valeur"], v["limite"])
        f, val, lim = "e ≤ min(s<sub>th</sub> ; s<sub>max</sub>)", f"e = {_rond(e_txt)} cm", f"s<sub>lim</sub> = {s_txt} cm"
    sous = C.esc(_piece(v, s))
    if k == "tau" and v.get("besoin"):
        sous += " · " + BESOINS.get(v["besoin"], v["besoin"])
    if v.get("motifs"):
        sous += " · " + ", ".join(MOTIFS.get(m, m) for m in v["motifs"])
    return {"nom": C.esc(COURTS.get(k, v["nom"])), "sous": sous, "formule": f, "valeur": val, "limite": lim, "taux": C.pct(v["taux"]), "niveau": _niv(v), "gov": gov}


# ------------------------------------------------------------------ le dessin et son en-tête
def _efforts_txt(s: Dict) -> str:
    return " · ".join(x for x in (f"M<sub>inf</sub> = {C.nb(s['M_inf'])} kN·m" if s["M_inf"] else "",
                                  f"M<sub>sup</sub> = {C.nb(s['M_sup'])} kN·m" if s["M_sup"] else "", f"V = {C.nb(s['V'])} kN") if x)


def _efforts_plat(s: Dict) -> str:
    """Les efforts en texte simple (le titre d'une coupe de la vue « Toutes » : le dessin abaisse « _inf »), tels que saisis —
    l'écriture des champs et de l'en-tête (lot DH, étape 5)."""
    return " · ".join(x for x in (f"M_inf {C.saisie(s['M_inf'])} kN·m" if s["M_inf"] else "",
                                  f"M_sup {C.saisie(s['M_sup'])} kN·m" if s["M_sup"] else "", f"V {C.saisie(s['V'])} kN") if x)


def _resume_etriers(geo: Dict) -> str:
    """« 2 cadres Ø10 + 1 épingle Ø8 · e = 20 cm » : la ligne 2 de l'en-tête du dessin (et la lecture d'une poutre
    verrouillée)."""
    compte: Dict = {}
    for cd in geo["etriers"]["cadres"]:
        cle = ("épingle" if cd["type"] == "epingle" else "cadre", int(cd["d"]))
        compte[cle] = compte.get(cle, 0) + 1
    morceaux = [f"{n} {nom}{'s' if n > 1 else ''} Ø{d}" for (nom, d), n in compte.items()]
    out = " + ".join(morceaux) + f" · e = {C.nb(geo['etriers']['pas'])} cm"
    lat = geo.get("laterales") or {}
    if lat.get("n"):
        out += f" · latérales 2 × {lat['n']}Ø{int(lat['d'])}" + (" (auto)" if lat.get("auto") else "")
    return out


def _entete(p: Dict, titre: str, lignes: List[str], efforts: Optional[Dict]) -> str:
    """L'en-tête technique d'une vue (api_web/etabli_compact.py) : deux lignes (la section et ses matériaux ; les
    étriers) et, à droite, la bande compacte des efforts — une fois, sans couleur d'alerte."""
    # (les efforts sont des SAISIES : écrits tels que saisis — « 120,125 », jamais « 120,1 » ; la bande les pose tels
    #  quels, api_web/etabli_compact._valeur_bande ; lot DH, étape 4, K5.3c)
    bande = None if efforts is None else [("M", "inf", C.saisie(efforts["M_inf"]), "kN·m"),
                                          ("M", "sup", C.saisie(efforts["M_sup"]), "kN·m"), ("V", "", C.saisie(efforts["V"]), "kN")]
    return E.entete(titre, f'{C.nb(p["b"])} × {C.nb(p["h"])} cm · {C.esc(p["beton"])} · B{p["fyk"]}', lignes, bande)


def _coupe(s: Dict, i: int, titre: str = "", sous_titre: str = "", k: float = 1.0) -> Dict:
    """La coupe cotée d'une section (api_web/coupe_ba.py), ses pièces cliquables préfixées « s<i>. » ; ``k`` : l'agrandissement
    de ses textes. Titrée (la vue « Toutes »), elle ne porte pas de cotes : b et h sont ceux de la poutre, dits en tête, et
    chaque section a sa vue cotée — à trois coupes de front, les cotes tombaient à 5 px (étape 5, E2b)."""
    geo = dict(s["geometrie"])
    tendu = "sup" if s["M_sup"] > s["M_inf"] else "inf"
    geo["tendu"] = tendu
    d = s["grandeurs"][f"d_{tendu}"]
    return CB.coupe(geo, i, d, not titre, titre, sous_titre, k)


def _vues(p: Dict, r: Dict) -> List[Dict]:
    vues = []
    for i, s in enumerate(r["sections"]):
        geo = s["geometrie"]
        # l'en-tête, comme celui des dalles (DAL5a ; lot 4, E15) : le titre et la bande des efforts — plus la ligne des
        # lits, que le dessin nomme (« L1 : 2Ø16 ») ; la ligne des étriers reste : le dessin ne dit ni leur Ø ni leur pas
        lignes = [_resume_etriers(geo)]
        vues.append({"cle": f"s{i}", "titre": f"Section {s['nom']}", "court": s["nom"], "svg": CB.ecran(f"pba_{i}", f"Coupe de la section {s['nom']}", lambda k, s=s, i=i: [_coupe(s, i, k=k)]),
                     "entete": _entete(p, f"SECTION {s['nom']}", lignes, s), "legende": ""})
    if len(r["sections"]) > 1:
        vues.append({"cle": "toutes", "titre": "Toutes les sections", "court": "Toutes",
                     "svg": CB.ecran("pba_toutes", "Coupes de toutes les sections",
                                     lambda k: [_coupe(s, i, s["nom"], _efforts_plat(s), k) for i, s in enumerate(r["sections"])]),
                     "entete": _entete(p, "TOUTES LES SECTIONS", [f"{len(r['sections'])} sections · même échelle"], None), "legende": ""})
    return vues


# ------------------------------------------------------------------ les résultats : un bloc par section
def _calculer(p: Dict) -> Dict:
    try:
        return MO.verifier(p)
    except ValueError as e:                                     # pragma: no cover — normaliser l'a déjà refusé
        return {"erreur": str(e)}


def _niveau_note(r: Dict) -> str:
    """Le niveau d'une poutre calculée : non conforme (méthode ou dispositions) > données incomplètes (une section sans
    effort) > à vérifier (une observation à examiner) > le taux."""
    if "taux_max" not in r:
        return "x"
    if r["statut_complet"] == MO.NOK:
        return "r"
    if not r["sollicitee"]:
        return "n"
    if r["statut_complet"] == MO.WARN:
        return "v"
    return C.niveau(r["taux_max"])


def _cle_gouv(v: Dict):
    """La règle du verdict (celle des dalles, api_web/dalle._cle_gouv) : une vérification NON CONFORME d'abord — acier
    excessif ou d utile ≤ 0 le sont sous 100 % —, puis le plus grand taux."""
    return (v["etat"] == MO.NOK, v["taux"])


def gouvernante(r: Dict):
    """(section, vérification) que le verdict nomme : la plus chargée (celle du moteur) ; dans une poutre NON CONFORME,
    la plus chargée de celles que le moteur déclare non conformes. On CHOISIT parmi les vérifications du moteur ; rien
    n'est recalculé. À égalité, la première dans l'ordre de l'écran (comme le moteur). Audit du 28/11/2026, F11 : le
    résumé disait « Non conforme · 90 % » d'une hauteur conforme, la non-conformité étant ailleurs."""
    return max(((s, v) for s in r["sections"] for v in s["verifications"]), key=lambda x: _cle_gouv(x[1]))


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE : sa poutre la plus chargée — une poutre non conforme d'abord (la règle de gouvernante()) ;
    « Données incomplètes » dès qu'une section n'a aucun effort. Une poutre non conforme par ses seules DISPOSITIONS
    (aucune vérification n'est « nok ») nomme la section et ses dispositions constructives."""
    calcules = [(i, r) for i, r in enumerate(resultats) if "taux_max" in r]
    if not calcules:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    gouv = {i: gouvernante(r) for i, r in calcules}
    i = max(gouv, key=lambda k: (_cle_gouv(gouv[k][1]), k))          # (à égalité, la dernière : comme avant)
    r = resultats[i]
    s_g, v_g = gouv[i]
    niv = C.pire_niveau(map(_niveau_note, resultats))
    quoi = f"section {s_g['nom']} · {v_g['nom']}"
    if v_g["etat"] != MO.NOK:
        # aucune vérification non conforme : une section l'est-elle par ses dispositions ?
        k_d = next((k for k, q in calcules if any(s["dispositions"]["etat"] == MO.NOK for s in q["sections"])), None)
        if k_d is not None:
            i, r = k_d, resultats[k_d]
            s_d = next(s for s in r["sections"] if s["dispositions"]["etat"] == MO.NOK)
            s_g, v_g = gouvernante(r)
            quoi = f"section {s_d['nom']} · Dispositions constructives"
    out = {"taux": C.pct(v_g["taux"]) if niv != "n" else None, "niveau": niv, "statut": C.STATUTS[niv][1],
           "gouvernant": f"{etat['poutres'][i].get('nom') or 'Poutre'} · {quoi}"}
    if niv in C.STATUTS_COURTS:
        out["court"] = C.STATUTS_COURTS[niv]   # la pastille du téléphone
    return out


def elements(etat: Dict, resultats: List[Dict]) -> str:
    """Rien : les poutres de la note sont l'ARBORESCENCE des données (``arbre``), avec leurs rubriques."""
    return ""


def _hyps(p: Dict, r: Dict) -> List[str]:
    m = r["materiaux"]
    # l'enrobage LU par le calcul (un enrobage nul est lu 3 cm, comme l'écran Streamlit), et le saisi quand il diffère :
    # la note écrit le même (audit du 28/11/2026, F19 : « enrobage 0 cm » ici, « c = 3,0 cm » dans la note)
    ec = r["sections"][0]["grandeurs"]["enrobage_calcul"]
    enrob = f"enrobage {C.nb(ec)} cm" + (f" (saisi {C.nb(p['enrobage'])} cm)" if abs(ec - float(p["enrobage"])) > 1e-9 else "")
    return [f"Béton <b>{C.esc(m['beton'])}</b> · f<sub>ck,cube</sub> = {C.nb(m['fck_cube'])} N/mm²",
            f"Acier <b>B{int(m['fyk'])}</b> · f<sub>yd</sub> = f<sub>yk</sub> / γ<sub>s</sub> = {int(m['fyk'])} / {C.nb(m['gamma_s'])} = {C.fr(m['fyd'], 1)} N/mm²",
            f"α<sub>b</sub> = {C.nb(m['alpha_b'])} · μ = {C.nb(m['mu'], 4)}",
            f"b × h = {C.nb(p['b'])} × {C.nb(p['h'])} cm · {enrob}"]


def _pied(critere: str) -> str:
    return (f'<div class="ck-crit"><span><b>Critère</b> {critere}</span>'
            f'<span><b>Référence</b> méthode du bureau — {REFERENCE_ECRAN}</span></div>')


# les groupes de la liste de contrôle, dans l'ordre où on les traite : ce qui demande une action d'abord
GROUPES_OBS = ((DI.NOK, "Non conformes"), (DI.WARN, "À examiner"), (DI.JUST, "Examinées et justifiées par l'ingénieur"),
               (DI.OK, "Conformes automatiquement"))
# comment corriger une non-conformité (la liste de contrôle le dit à côté de l'observation)
CORRIGER = {"lit": "réduire le nombre de barres ou leur Ø, ou élargir la section",
            "entre_lits": "imposer un entraxe vertical plus grand au lit (e<sub>v</sub>) ou porter le jeu entre lits (Options)",
            "cadre": "réduire l'entraxe imposé ou le nombre de barres",
            "cadre_v": "éloigner le lit du parement (e<sub>1</sub> position ≥ c + Ø étrier + Ø/2), ou vider la position (automatique)",
            "faces": "réduire les lits ou augmenter la hauteur",
            "laterales": "changer le nombre de latérales ou leur Ø",
            "enrobage": "augmenter l'enrobage ou le Ø des étriers (c + Ø étrier ≥ max(Ø ; 10 mm) + Δc<sub>dev</sub>)",
            "enrobage_etrier": "augmenter l'enrobage (c ≥ max(Ø étrier ; 10 mm) + Δc<sub>dev</sub>)",
            "rho_w": "réduire le pas ou augmenter le Ø des étriers (ρ<sub>w</sub> ≥ 0,08·√f<sub>ck</sub> / f<sub>yk</sub>)",
            "brins": "ajouter un cadre intérieur ou une épingle (rubrique Étriers)"}
# … et son nom court, là où le sélecteur d'armatures dit ce qu'une disposition rendrait non conforme (les vérifications :
# COURTS) ; mêmes clés que CORRIGER
NON_CONFORMES = {"lit": "espacement entre barres", "entre_lits": "espacement entre lits", "cadre": "barres hors de l'étrier",
                 "cadre_v": "barres dans l'enrobage", "faces": "espacement entre faces", "laterales": "armatures latérales",
                 "enrobage": "enrobage", "enrobage_etrier": "enrobage des étriers", "rho_w": "étriers minimaux",
                 "brins": "écartement des brins"}
# (l'angle sans barre et l'épingle sans barre haute le disent déjà dans leur texte : « barres de montage à prévoir »)
EXAMINER = {"superposes": "choisir la répartition « Superposée », ou justifier",
            "position_cadre": "choisir les barres du cadre parmi celles du lit 1",
            "yG_impose": "vider le y<sub>G</sub> imposé (calculé), ou justifier"}


def _piece_obs(i: int, it: Dict) -> str:
    """La pièce qu'une observation désigne (la clé ``data-sel`` du dessin, ``data-cible`` des données) : un clic sur
    l'observation la montre — le lit, le cadre, les latérales ; le béton (b, h, c) pour l'enrobage et les faces."""
    k = it["id"].split(":")
    if it["cle"] in ("lit", "cadre", "cadre_v", "entre_lits", "superposes"):
        return f"s{i}.lit-{k[1]}-{k[2]}"
    if it["cle"] == "yG_impose":
        return f"s{i}.lit-{k[1]}-0"
    if it["cle"] in ("angles_cadre", "epingle", "position_cadre"):
        return f"s{i}.cadre-{k[1]}"
    if it["cle"] in ("rho_w", "brins"):
        return f"s{i}.cadre-0"
    if it["cle"] == "laterales":
        return f"s{i}.lat"
    return f"s{i}.beton"


def _symboles(texte: str) -> str:
    """Un texte du moteur, ses symboles avec leur indice (« ρw » : ρ<sub>w</sub>) — la règle commune, ``commun.indices``."""
    return C.phrase(texte)


def _observation(i: int, it: Dict, regle: str) -> str:
    """Une observation de la liste de contrôle : l'état (conforme automatiquement, non conforme, à examiner, examinée et
    justifiée), la valeur et son minimum, ce qu'il faut faire ; « Marquer examinée » pour une observation À EXAMINER
    seulement — jamais pour une non-conformité, qui ne se lève qu'en corrigeant."""
    eff = it["etat_eff"]
    niv, txt = ETATS_OBS[eff]
    val = ""
    u = it.get("unite") or "mm"
    ecrit = (lambda x: C.fr(x, 2)) if u == "‰" else _mm          # (ρw en ‰ au centième, le reste en mm entiers)
    if it["libre"] is not None and it["cle"] in ("cadre", "cadre_v"):
        val = f'<span class="v">débord {_mm(-it["libre"])} mm</span>'
    elif it["libre"] is not None and it.get("maxi") is not None:
        val = f'<span class="v">{ecrit(it["libre"])} {"≤" if it["libre"] <= it["maxi"] else "&gt;"} {ecrit(it["maxi"])} {u}</span>'
    elif it["libre"] is not None and it["mini"]:
        val = f'<span class="v">{ecrit(it["libre"])} {"≥" if it["libre"] >= it["mini"] else "&lt;"} {ecrit(it["mini"])} {u}</span>'
    elif it["libre"] is not None:
        # (un minimum nul — les latérales : rien ne touche — l'espacement libre seul ; audit du 28/11/2026, PF-15 : la
        #  ligne s'affichait sans valeur)
        val = f'<span class="v">{_mm(it["libre"])} mm</span>'
    bas = f'<span class="et-mot {niv}">{txt}</span>' if eff != DI.OK else ""
    act = ""
    if eff == DI.NOK and it["cle"] in CORRIGER:
        bas += f'<span class="o-a">Corriger : {CORRIGER[it["cle"]]}</span>'
    elif eff == DI.WARN:
        if it.get("justification_perimee") is not None:
            bas += f'<span class="o-a">La disposition a changé : justification à revoir (« {C.esc(it["justification_perimee"])} »)</span>'
        elif it["cle"] in EXAMINER:
            bas += f'<span class="o-a">{EXAMINER[it["cle"]]}</span>'
        act = (f'<button type="button" class="et-just" data-justifier="{i}" data-obs="{C.esc(it["id"])}" data-empreinte="{C.esc(it["empreinte"])}">'
               f'{C.icon("check")}Marquer examinée…</button>')
    elif eff == DI.JUST:
        j = it.get("justification") or ""
        bas += f'<span class="o-a">{"« " + C.esc(j) + " »" if j else "sans commentaire"}</span>'
        act = (f'<button type="button" class="et-just et-dej" data-dejustifier="{i}" data-obs="{C.esc(it["id"])}">'
               f'{C.icon("x")}Annuler</button>')
    return (f'<div class="et-obs {niv}" data-obs="{C.esc(it["id"])}" data-piece="{_piece_obs(i, it)}" title="Montrer la pièce">'
            f'<span class="et-pt-e {niv}"></span><div class="ob">'
            f'<div class="o1"><span class="t">{_symboles(it["texte"])}</span>{val}</div>'
            f'{f"<div class=o2>{bas}</div>" if bas else ""}{f"<div class=o3>{act}</div>" if act else ""}'
            f'{f"<div class=o-r>{regle}</div>" if regle else ""}</div></div>')


def _dispositions(i: int, s: Dict) -> str:
    """La ligne « Dispositions constructives » et sa LISTE DE CONTRÔLE (dépliée au clic) : d'abord ce qui demande une
    action (non conforme, à examiner), puis ce qui est justifié, puis ce qui est conforme automatiquement."""
    dispo = s["dispositions"]
    cpt = dispo["compte"]
    morceaux = [f"{cpt[DI.NOK]} non conforme{'s' if cpt[DI.NOK] > 1 else ''}" if cpt[DI.NOK] else "",
                f"{cpt[DI.WARN]} à examiner" if cpt[DI.WARN] else "",
                f"{cpt[DI.JUST]} justifiée{'s' if cpt[DI.JUST] > 1 else ''}" if cpt[DI.JUST] else "",
                f"{cpt[DI.OK]} conforme{'s' if cpt[DI.OK] > 1 else ''}" if cpt[DI.OK] else ""]
    resume = " · ".join(m for m in morceaux if m)
    etat = DI.NOK if cpt[DI.NOK] else (DI.WARN if cpt[DI.WARN] else (DI.JUST if cpt[DI.JUST] else DI.OK))
    niv, txt = ETATS_OBS[etat]
    if etat == DI.JUST:
        txt = "Conforme · justifiées"
    regle_smin = (f"s<sub>min</sub> = max(Ø ; d<sub>g</sub> + {C.nb(DI.K2)} ; {C.nb(DI.S_ABS)}) mm — "
                  f"{_mm(dispo['s_min_ref'])} mm pour Ø20, d<sub>g</sub> = {C.nb(dispo['dg'])} mm (EC2 8.2(2))")
    obs = ""
    for e, titre in GROUPES_OBS:
        its = [it for it in dispo["items"] if it["etat_eff"] == e]
        if not its:
            continue
        obs += f'<div class="et-obs-g {ETATS_OBS[e][0]}">{titre}<span>{len(its)}</span></div>'
        obs += "".join(_observation(i, it, regle_smin if it["cle"] in ("lit", "entre_lits", "faces") and e == DI.NOK else "") for it in its)
    return (f'<div class="el vc et-dispo" data-dispo="{i}" title="Afficher chaque observation"><div class="l1"><b>Dispositions constructives</b>'
            f'<span class="et-mot {niv}">{txt}</span></div><div class="l2"><span class="cmp">{resume}</span>'
            f'{C.icon("chevron-down")}</div></div><div class="et-obs-l" data-dispo-l="{i}">{obs}</div>')


# ------------------------------------------------------------------ le taux d'armature simplifié (option)
COLONNES_TA = ("Armature", "Longueur d'une pièce", "Masse au mètre", "Longueur au mètre", "Part")
COLONNES_TA_POUTRE = ("Section", "Acier · béton", "Masse", "Longueur", "Taux")
NON_COMPTE_TA = ("Ratio d'avant-métré, au mètre courant : les ancrages, les recouvrements, les arrêts de barres et les abouts "
                 "ne sont pas détaillés — la majoration les couvre forfaitairement. La page « Taux d'armature » les détaille.")


def _ta_hyps(ta: Dict) -> List[str]:
    r = ta["reglages"]
    return [f"Majoration <b>{C.nb(r['majoration'])} %</b>", f"Retour d'étrier <b>{C.nb(r['retour'])} cm</b>, compté deux fois",
            f"Arrondi au <b>{C.nb(r['arrondi'])} kg/m³</b> supérieur", f"Acier {C.fr(TA.RHO_ACIER, 0)} kg/m³"]


def _ta_part(x: float) -> str:
    """Une part de la masse, en pour cent entier (« 36 % ») — pas un taux d'utilisation : aucune couleur."""
    return f"{C.fr(100.0 * x, 0)}{C.NBSP}%"


def _ta_lignes(sec: Dict) -> List[Dict]:
    """Le tableau d'une section : une ligne par lit, par cadre, par épingle, puis les latérales."""
    out = []
    for x in sec["lignes"]:
        f = x.get("formule")
        if f and f["forme"] == "cadre":
            fo = (f"2·(w + h − 2c) + 2·retour = 2·({C.nb(f['largeur'], 2)} + {C.nb(f['hauteur'], 2)}) + 2·{C.nb(f['retour'])} = "
                  f"{C.nb(f['l_cm'], 2)} cm")
        elif f:
            fo = f"(h − 2c) + 2·retour = {C.nb(f['hauteur'], 2)} + 2·{C.nb(f['retour'])} = {C.nb(f['l_cm'], 2)} cm"
        else:
            fo = "1 m par barre"
        par_m = x["famille"] == "etriers"
        n = C.fr(x["n"], 2) if par_m else str(int(x["n"]))
        sous = f"{n} Ø{int(x['d'])}{' par mètre' if par_m else ''} · {C.fr(x['masse_lineique'], 3)} kg/m"
        out.append({"nom": C.esc(x["position"]), "sous": sous, "formule": fo, "valeur": f"{C.fr(x['masse'], 2)}{C.NBSP}kg/m",
                    "limite": f"{C.fr(x['l_totale'], 2)}{C.NBSP}m", "niveau": "c", "etat_txt": _ta_part(x["part"])})
    return out


def _ta_detail_section(sec: Dict) -> str:
    """Le détail d'une section : la masse au mètre, la majoration, le volume, le taux brut, le taux arrondi."""
    fx = [{"parts": ["m", "Σ masses", " + ".join(C.fr(x["masse"], 2) for x in sec["lignes"])], "res": f"{C.fr(sec['masse'], 2)} kg/m"},
          {"parts": ["m_maj", f"m · (1 + {C.nb(sec['majoration'])} %)", f"{C.fr(sec['masse'], 2)} · {C.nb(1 + sec['majoration'] / 100.0, 4)}"],
           "res": f"{C.fr(sec['masse_majoree'], 2)} kg/m"},
          {"parts": ["V_c", "b · h · 1 m"], "res": f"{C.fr(sec['volume'], 4)} m³/m"},
          {"parts": ["taux brut", "m_maj / V_c", f"{C.fr(sec['masse_majoree'], 2)} / {C.fr(sec['volume'], 4)}"],
           "res": f"{C.fr(sec['taux_brut'], 1)} kg/m³"},
          {"parts": ["taux", f"arrondi au {C.nb(sec['arrondi'])} kg/m³ supérieur"], "res": f"{C.fr(sec['taux'], 0)} kg/m³"}]
    return f'<div class="ck-g"><div class="ck-t">Au mètre courant</div>{C.lignes_fx(fx)}</div>'


def _ta_pied() -> str:
    return (f'<div class="ck-crit"><span><b>Ce qui n\'est pas compté</b> {C.esc(NON_COMPTE_TA)}</span>'
            f'<span><b>Référence</b> {REFERENCE_ECRAN}</span></div>')


def _ta_section(i: int, sec: Dict, nom_p: str) -> tuple:
    """La ligne « Taux d'armature » du bloc d'une section, et sa fenêtre de calcul. Rend (html, volet)."""
    lg = f" · sur {C.saisie(sec['longueur'], 2)}{C.NBSP}m" if sec.get("longueur") else ""
    # court : la colonne des résultats fait 316 px (« … · 180 l/m de béton · sur 4,00 m » y était coupé) ; le volume de
    # béton au mètre est dans la fenêtre de calcul
    cmp_ = (f"{C.fr(sec['masse'], 2)}{C.NBSP}kg/m d'acier · + {C.nb(sec['majoration'])}{C.NBSP}%{lg}")
    ligne = C.ligne_verif("Taux d'armature", cmp_, None, "c", calcul=f"s{i}-ta", etat_txt=f"{C.fr(sec['taux'], 0)}{C.NBSP}kg/m³")
    return ligne, ""


def _ta_volets(ta: Dict, p: Dict, nom_p: str) -> str:
    """Les fenêtres de calcul du taux d'armature : une par section (« s<i>-ta »), une pour la poutre (« ta »)."""
    hyps = _ta_hyps(ta)
    dims = f"{C.nb(p['b'])} × {C.nb(p['h'])} cm · enrobage {C.nb(p['enrobage'])} cm"
    out = ""
    for i, sec in enumerate(ta["sections"]):
        out += C.fenetre_calcul(f"s{i}-ta", f"{nom_p} · section {C.esc(sec['nom'])} · taux d'armature",
                                f"{dims} · pas {C.nb(sec['pas'])} cm · au mètre courant", hyps, _ta_lignes(sec),
                                _ta_detail_section(sec), _ta_pied(), colonnes=COLONNES_TA)
    lignes = []
    for sec in ta["sections"]:
        a_lg = bool(sec.get("longueur"))
        lignes.append({"nom": f"Section {C.nom_tape(sec['nom'])}", "sous": "" if a_lg else "sans longueur : non comptée",
                       "formule": f"{C.fr(sec['masse_majoree'], 2)}{C.NBSP}kg/m · {C.fr(sec['volume'], 4)}{C.NBSP}m³/m",
                       "valeur": f"{C.fr(sec['masse_majoree'] * sec['longueur'], 1)}{C.NBSP}kg" if a_lg else "—",
                       "limite": f"{C.saisie(sec['longueur'], 2)}{C.NBSP}m" if a_lg else "—", "niveau": "c",
                       "etat_txt": f"{C.fr(sec['taux'], 0)}{C.NBSP}kg/m³"})
    tp = ta["poutre"]
    if tp:
        fx = [{"parts": ["L", "Σ l_i"], "res": f"{C.metres(tp['longueur'])} m"},
              {"parts": ["M", "Σ (m_maj,i · l_i)"], "res": f"{C.fr(tp['masse'], 1)} kg"},
              {"parts": ["V_c", "Σ (b · h · l_i)"], "res": f"{C.fr(tp['volume'], 3)} m³"},
              {"parts": ["taux brut", "M / V_c", f"{C.fr(tp['masse'], 1)} / {C.fr(tp['volume'], 3)}"], "res": f"{C.fr(tp['taux_brut'], 1)} kg/m³"},
              {"parts": ["taux", f"arrondi au {C.nb(ta['reglages']['arrondi'])} kg/m³ supérieur"], "res": f"{C.fr(tp['taux'], 0)} kg/m³"}]
        detail = f'<div class="ck-g"><div class="ck-t">La poutre</div>{C.lignes_fx(fx)}</div>'
        sous = f"{dims} · {C.metres(tp['longueur'])} m"
    else:
        detail = ('<div class="ck-g"><div class="ck-t">La poutre</div><div class="fx"><span>Aucune section n\'a de longueur : '
                  'la donner dans la rubrique « Sections et sollicitations ».</span></div></div>')
        sous = dims
    out += C.fenetre_calcul("ta", f"{nom_p} · taux d'armature de la poutre", sous, hyps, lignes, detail, _ta_pied(),
                            colonnes=COLONNES_TA_POUTRE)
    return out


MANQUE_LONGUEUR = "Donner une longueur à chaque section (rubrique « Sections et sollicitations ») : elles deviennent les tronçons de la poutre."


def _ta_detailler(ta: Dict) -> str:
    """« Détailler dans Taux d'armature » : la poutre ouverte part dans le module détaillé (une note neuve : ses
    sections deviennent des tronçons, ses lits des barres, ses cadres des zones d'étriers — ``transmettre``). Éteint, et
    il dit pourquoi, tant qu'une section n'a pas de longueur."""
    pret = bool(ta["poutre"]) and not ta["poutre"]["sans_longueur"]
    etat = "" if pret else f' disabled aria-disabled="true" title="{C.esc(MANQUE_LONGUEUR)}"'
    aide = "" if pret else '<i>une longueur par section</i>'
    return (f'<button type="button" class="pt-detailler" data-transmettre="taux"{etat}>{C.icon("arrow-up-right")}'
            f'<span>Détailler dans Taux d\'armature</span>{aide}</button>')


def _ta_tete(ta: Dict, dans_note: bool = False) -> str:
    """Sous le nom de la poutre : son taux d'armature (un clic ouvre le calcul) — ou ce qui manque pour l'avoir —, puis
    le bouton qui l'envoie dans le module détaillé. ``dans_note`` : la note de calcul le donnera aussi (c'est dit)."""
    tp = ta["poutre"]
    if not tp:
        return ('<button type="button" class="pt-tete-ta vide" data-calcul="ta" title="Voir le calcul"><span>Taux d\'armature</span>'
                '<i>donner une longueur aux sections</i></button>' + _ta_detailler(ta))
    sans = len(tp["sans_longueur"])
    reste = f" · {sans} section{'s' if sans > 1 else ''} sans longueur" if sans else ""
    reste += " · écrit dans la note" if dans_note else ""
    return (f'<button type="button" class="pt-tete-ta" data-calcul="ta" title="Voir le calcul"><span>Taux d\'armature</span>'
            f'<b>{C.fr(tp["taux"], 0)}{C.NBSP}kg/m³</b><i>{C.fr(tp["masse"], 1)}{C.NBSP}kg · {C.fr(tp["volume"], 3)}{C.NBSP}m³ · '
            f'{C.metres(tp["longueur"])}{C.NBSP}m{reste}</i></button>' + _ta_detailler(ta))


def _bloc(i: int, s: Dict, nom_p: str, hyps: List[str], gouv: Dict, niv_note: str, ta: Optional[Dict] = None) -> tuple:
    """Le bloc d'UNE section : l'en-tête (son nom, son état, coloré), les efforts, les vérifications (deux lignes, un
    clic ouvre le détail), la liste de contrôle des dispositions, puis — option allumée — son taux d'armature. Rend
    (html, volets)."""
    cls, etat_txt = _etat_bloc(s)
    rows, volets = "", ""
    t_s = max(v["taux"] for v in s["verifications"])
    for v in s["verifications"]:
        # (les barres se NOMMENT ici, en texte : elles se choisissent à gauche seulement — E15, lot 4, comme les dalles)
        rows += C.ligne_verif(COURTS.get(v["cle"], v["nom"]), _comparaison(v, s), C.pct(v["taux"]), _niv(v), calcul=f"s{i}-{v['cle']}",
                              piece=_piece_verif(v, s), gov=(s["nom"] == gouv["section"] and v["cle"] == gouv["cle"] and niv_note != "n"))
        detail = f'<div class="ck-g"><div class="ck-t">{C.esc(v["nom"])}</div>{C.lignes_fx([_formule(f) for f in v["formules"]])}</div>'
        volets += C.fenetre_calcul(f"s{i}-{v['cle']}", f"{nom_p} · section {C.esc(s['nom'])} · {C.esc(COURTS.get(v['cle'], v['nom']).lower())}",
                                   f"{_efforts_txt(s)} · méthode du bureau", hyps, [_ligne_tableau(v, s, True)], detail, _pied(CRITERES[v["cle"]]))
    for nv in s["non_verifiees"]:
        rows += C.ligne_verif(COURTS.get(nv["cle"], nv["nom"]), C.esc(nv["raison"]), None, "c", etat_txt="non effectuée")
    rows += _dispositions(i, s)
    if ta:
        rows += _ta_section(i, ta["sections"][i], nom_p)[0]
    lignes = [_ligne_tableau(v, s, v["taux"] == t_s) for v in s["verifications"]]
    detail = "".join(f'<div class="ck-g"><div class="ck-t">{C.esc(v["nom"])}</div>{C.lignes_fx([_formule(f) for f in v["formules"]])}</div>'
                     for v in s["verifications"])
    volets += C.fenetre_calcul(f"s{i}", f"{nom_p} · section {C.esc(s['nom'])}", f"{_efforts_txt(s)} · méthode du bureau", hyps, lignes, detail)
    return E.bloc(i, f"Section {s['nom']}", cls, etat_txt, _efforts_txt(s), rows), volets


def resultat(etat: Dict) -> Dict:
    p = _poutre(etat)
    r = MO.verifier(p)
    resultats = [r if i == etat["actif"] else _calculer(q) for i, q in enumerate(etat["poutres"])]
    niv_note = _niveau_note(r)
    nom_p = C.esc(p.get("nom") or "Poutre")
    hyps = _hyps(p, r)
    blocs, volets = "", ""
    ta = r.get("taux_armature")
    # la ligne « gouvernante » : celle que le verdict nomme (gouvernante() : une non conforme d'abord — audit F11)
    s_g, v_g = gouvernante(r)
    gouv = {"section": s_g["nom"], "cle": v_g["cle"]}
    for i, s in enumerate(r["sections"]):
        h, v = _bloc(i, s, nom_p, hyps, gouv, niv_note, ta)
        blocs += h
        volets += v
    messages = "".join(C.message(C.esc(a["message"])) for a in r.get("avertissements", []))
    avis = AVIS.get(etat.pop(CLE_AVIS, None), "")
    if avis:
        messages = C.message(avis) + messages
    tete = E.tete_resultats(nom_p, f'{C.nb(p["b"])} × {C.nb(p["h"])} cm · {C.esc(p["beton"])} · B{p["fyk"]}')
    if ta:
        tete += _ta_tete(ta, bool((p.get("taux") or {}).get("note")))
        volets += _ta_volets(ta, p, nom_p)
    pied = ""                                     # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos``)
    # l'état de la NOTE (toutes ses poutres) dans l'en-tête du panneau : utile dès deux poutres ; seule, chaque section dit le sien
    statut = C.statut(C.pire_niveau(map(_niveau_note, resultats))) if len(etat["poutres"]) > 1 else ""
    fiches_ = etat.get("fiches") or []
    # sous les blocs, ce que le calcul ne vérifie pas, en une phrase (la même que la dalle coulée en place, E15)
    return {"resultat": f'<div class="pbody">{tete}<div class="et-blocs">{blocs}</div>{messages}{C.aide(NON_VERIFIEES_POUTRE)}</div>{pied}',
            "volets": volets,
            "vues": _vues(p, r) + FI.vues(fiches_), "phrase": "", "statut_html": statut, "resume": resume_note(etat, resultats),
            "donnees": arbre(etat, r, [_niveau_note(x) for x in resultats]) + FI.bloc(fiches_), "elements": elements(etat, resultats)}


# ------------------------------------------------------------------ la bibliothèque de la note (docs/site/BIBLIOTHEQUES.md § 2.4, § 2.5)
def _phi_max(p: Dict, cle: str) -> int:
    """Le plus gros Ø des lits (« inf », « sup ») ou des cadres (« etriers ») de toutes les sections de la poutre."""
    if cle == "etriers":
        return max((int(e["d"]) for s in p["sections"] for e in s["etriers"]), default=int(EN.ETRIER_DEFAUT["d"]))
    return max((int(li["d"]) for s in p["sections"] for li in s[cle]), default=int(EN.LIT_DEFAUT["d"]))


def _couples(etat: Dict, p: Dict) -> List:
    """Les barres dont l'enrobage dépend, pour UNE valeur écrite dans toute la poutre (audit du 23/12/2026, BETO-09) :
    [[Ø de la barre, Ø de l'étrier, où], …], la plus grosse d'abord. Par section, le premier lit inférieur (au feu, la
    barre la plus fine commande : c = a − Ø/2 − Ø_étrier) et la plus grosse barre (l'adhérence), avec l'étrier qui place
    ses lits. « où » nomme les sections, rien quand toutes portent ce couple. Le plus gros Ø de la poutre et son plus
    gros étrier ne sont le couple d'aucune barre : au feu, ils laissaient les autres sections trop près du parement."""
    noms: Dict = {}
    for s in p["sections"]:
        e = int(G.diametre_etrier(s["etriers"]))
        for d in {int(s["inf"][0]["d"]), max(int(li["d"]) for f in ("inf", "sup") for li in s[f])}:
            noms.setdefault((d, e), []).append(str(s["nom"]))
    de = f"{p.get('nom') or 'poutre'}, " if len(etat["poutres"]) > 1 else ""
    return [[d, e, "" if len(n) == len(p["sections"]) else f"{de}section{'s' if len(n) > 1 else ''} {', '.join(n)}"]
            for (d, e), n in sorted(noms.items(), reverse=True)]


def bibliotheque_prefill(etat: Dict) -> Dict:
    """Le panneau « Bibliothèque » d'une note de poutres ouvre la bibliothèque béton armé sur les ENROBAGES, préremplie
    avec ce que la poutre ouverte sait : l'élément, le béton, son granulat, la largeur (telle quelle, en mm : 19,95 cm arrondis à 200 mm
    passaient un seuil du feu — audit du 23/12/2026, BETO-06), et les barres de ses sections (``_couples`` : la rubrique
    montre celle qui gouverne) ; les ancrages, les bétons, les aciers (la nuance et γ_s : f_yd est celle de la note) et les
    sections reçoivent aussi leurs paramètres. L'écran peut tout changer ensuite (ses paramètres priment,
    api_web/routeur.bibliotheque) ; rien n'est écrit dans la poutre. Ce qu'elle sait est à la POUTRE (``memoire``,
    biblio_enrobages.PROPRES) : regarder une dalle ou un poteau dans le panneau ne le change pas."""
    p = _poutre(etat)
    phi = max(_phi_max(p, "inf"), _phi_max(p, "sup"))
    couples = _couples(etat, p)
    d, e, _ = couples[0]
    # (R-beton-02 : le granulat, + 5 mm d'adhérence au-delà de 32 mm ; la rubrique lit des millimètres entiers, de 4 à 63 —
    #  l'arrondi au-dessus garde le seuil : 31,5 devient 32, 32,5 devient 33)
    dg = min(63, max(4, math.ceil(p.get("dg") or EN.DEFAUTS_DETAIL["dg"])))
    siens = {"classe": p["beton"], "dg": dg, "phi": d, "phi_etrier": e, "couple": f"{d}/{e}", "b": _entier(round(p["b"] * 10, 3))}
    return {"bibliotheque": "beton", "rubrique": "enrobages",
            "params": {"enrobages": {"element": "poutre", "couples": couples, **siens, "memoire": {"poutre": siens}},
                       "ancrages": {"classe": p["beton"], "fyk": p["fyk"], "phi": phi},
                       "betons": {"classe": p["beton"]}, "aciers": {"nuance": f"B{p['fyk']}B", "gamma_s": p["gamma_s"]}, "sections": {"d": phi}}}


def bibliotheque_cibles(etat: Dict, rubrique: str, fiche: Dict) -> List[Dict]:
    """Ce que « Utiliser cette valeur » écrirait dans la poutre ouverte, par le chemin ordinaire de ``modifier`` :
    l'enrobage nominal (mm → cm), la classe de béton, la nuance. Une valeur que le module ne connaît pas (une classe
    hors de ses tableaux) est une cible dite IMPOSSIBLE, avec la raison — rien ne s'écrit jamais sans ce bouton."""
    p = _poutre(etat)
    nom = p.get("nom") or "la poutre"
    params = fiche.get("params") or {}
    if rubrique == "enrobages" and isinstance(fiche.get("valeur"), (int, float)) and not isinstance(fiche.get("valeur"), bool):
        cm = round(float(fiche["valeur"]) / 10.0, 2)
        return [{"chemin": ["enrobage"], "valeur": cm, "libelle": f"« c enrobage » de {nom}", "texte": f"c = {C.nb(cm)} cm",
                 "actuel": f"{C.nb(p['enrobage'])} cm", "possible": True, "raison": ""}]
    if rubrique == "betons":
        classe = str(params.get("classe") or "")
        ok = classe in EN.classes_beton()
        return [{"chemin": ["beton"], "valeur": classe, "libelle": f"« Béton » de {nom}", "texte": classe, "actuel": p["beton"], "possible": ok,
                 "raison": "" if ok else f"{classe} n'est pas dans les tableaux du bureau ({', '.join(EN.classes_beton())}) : la méthode ne le calcule pas"}]
    if rubrique == "aciers":
        nuance = str(params.get("nuance") or "")
        try:
            fyk = int(nuance[1:4])
        except ValueError:
            return []
        ok = fyk in EN.NUANCES
        return [{"chemin": ["fyk"], "valeur": fyk, "libelle": f"« Acier » de {nom}", "texte": f"B{fyk}", "actuel": f"B{p['fyk']}", "possible": ok,
                 "raison": "" if ok else f"B{fyk} n'est pas une nuance proposée ({', '.join(f'B{n}' for n in EN.NUANCES)})"}]
    return []


def fiches(etat: Dict, quoi: str, fiche=None, index=None) -> Optional[str]:
    """Les fiches de la bibliothèque incluses dans la note (api_web/fiches.py) : ajouter, retirer, monter, descendre ;
    un message quand la demande est refusée, l'état intact."""
    return FI.gerer(etat, quoi, fiche, index)


# ------------------------------------------------------------------ vers le module « Taux d'armature »
def transmettre(etat: Dict, vers: str, date: str = "") -> Dict:
    """« Détailler dans Taux d'armature » (api_web/routeur.transmettre) : la poutre OUVERTE convertie en une poutre du
    module détaillé par le moteur (``beton/taux/depuis_poutre.convertir`` : les sections deviennent des tronçons, les
    barres communes des barres filantes, le surplus des renforts, chaque composition d'étriers un type et chaque section
    une zone à son pas). Rend {"module", "nom", "etat"} — la note que l'écran crée ; rien n'est écrit dans celle-ci.
    ValueError (message à montrer tel quel) : une destination inconnue, une section sans longueur."""
    if vers != "taux":
        raise ValueError(f"Une poutre ne s'envoie pas vers « {str(vers)[:40]} ».")
    p = EN.normaliser(_poutre(etat))
    longueurs = [s.get("longueur") for s in p["sections"]]
    if any(lg is None for lg in longueurs):
        raise ValueError(MANQUE_LONGUEUR)
    from beton.taux import depuis_poutre as DP
    from . import taux as TX
    poutre_taux = DP.convertir(p, longueurs, date)
    etat_taux = TX.nouvel_etat()
    etat_taux["poutres"], etat_taux["actif"] = [poutre_taux], 0
    return {"module": TX.MODULE, "nom": f"{p.get('nom') or 'Poutre'} · taux d'armature", "etat": etat_taux}


# ------------------------------------------------------------------ la note PDF
def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
    """« note_pdf » : la note de calcul PDF de TOUTE la note (chaque poutre, chaque section), faite par le générateur
    validé de l'écran Streamlit (api_web/note_poutre.py) ; ``infos`` : le nom, le chantier et l'indice de la note."""
    if quoi != "note_pdf":
        return None
    from . import note_poutre as NP
    return NP.fichier(etat, infos)


# ------------------------------------------------------------------ le sélecteur d'armatures
def selecteur(etat: Dict, role: str, familles=None, froid: bool = True) -> str:
    """Les dispositions d'un lit pour une face d'une section, triées par section d'acier, calculées par le moteur.
    Celles qui ne se POSENT pas (barres qui se chevauchent ou sortent de l'étrier : « possible » faux) ne sont pas
    proposées ; la ★ va à la plus petite section qui tient, se pose et ne laisse rien non conforme (« optimal » du
    moteur) ; ce qu'une disposition rendrait non conforme est dit sur sa ligne, rouge."""
    face, i = role.split("-")
    p = _poutre(etat)
    s = p["sections"][int(i)]
    cands = [c for c in MO.candidats_armatures(p, s["nom"], face) if c["possible"] or c["retenue"]]
    i_o = next((k for k, c in enumerate(cands) if c["optimal"]), 0)
    i_c = next((k for k, c in enumerate(cands) if c["retenue"]), i_o)

    def prop(c):
        # (la position RÉELLE, celle des données et du dessin, puis l'axe de calcul — audit du 28/11/2026, F17 : « un lit
        #  à 6 cm du parement » d'une barre posée à 4,8 cm)
        t = (f"{c['nom']} · A<sub>s</sub> = {C.fr(c['aire'], 0)} mm² · un lit posé à {C.nb(c['reel'], 2)} cm du parement "
             f"(axe de calcul {C.nb(c['distance'], 2)} cm)")
        if c["serree"]:
            t += " · <b>espacement sous le minimum de l'EC2 (non conforme)</b>"
        if not c["possible"]:
            t += " · <b>ne se pose pas (barres trop serrées)</b>"
        for mot, cles in (("rend", c["degrade"]), ("laisse", c["laisse"])):          # (BETO-05 : l'enrobage, la hauteur…)
            if cles:
                t += f" · <b>{mot} non conforme{C.NBSP}: {', '.join(NON_CONFORMES.get(k) or COURTS[k].lower() for k in cles)}</b>"
        return t
    rows = [{"nom": c["nom"], "col": C.fr(c["aire"], 0), "taux": C.pct(min(c["taux"], 9.99)),
             "niveau": "r" if c["etat"] == MO.NOK or c["degrade"] or c["laisse"] else C.niveau(c["taux"]),
             "cur": c["retenue"], "opt": c["optimal"], "prop": prop(c)} for c in cands]
    face_txt = "inférieure" if face == "inf" else "supérieure"
    # (« Armature inférieure » : le mot des dalles, E15)
    return C.selecteur(role, f"Armature {face_txt} · section {C.esc(s['nom'])}", "un lit · triées par section d'acier · un clic retient la disposition",
                       "", rows, max(0, min(i_o, i_c) - 4), "mm²", etoile="la plus petite section qui tient et se pose")
