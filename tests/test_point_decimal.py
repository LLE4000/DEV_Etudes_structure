# -*- coding: utf-8 -*-
"""GARDE DE CLASSE « le point décimal » côté ÉCRAN, ROUTEUR et MOTEUR (lot DH, classe 4 ; plan G2, K4.1 à K4.9).

Les moteurs composaient leurs textes au point (« {x:g} », « {x:.2f} », « {x!r} ») et cinq convertisseurs posés après coup
les rattrapaient, chacun sur sa surface : un texte arrivé par un autre chemin gardait son point (« direction (1.00 ;
0.00) », « γQ = 1.5 », « portée 650.5 cm », « reçu -20.0 », « 0:0.5 ; 1:0.25 », « ELS bureau k = 141.2 »).

CE QUE LA GARDE LIT, par le ROUTEUR comme l'écran (tests/outils_gardes/rejeu.py) — le texte visible, la VALEUR et le TEXTE
INDICATIF des champs, les infobulles (title) et le <title> des dessins, les messages :
1. chaque cas de tests/reference_refonte/cas.py des 20 modules (chaque pas, chaque élément activé, chaque sélecteur
   annoncé), et la note PDF de chaque cas de RÉFÉRENCE des 12 modules qui en font ;
2. les 3 bibliothèques : chaque rubrique (ses défauts), plus les poutres et plaques des cas de la notation de la flèche ;
3. une saisie décimale tapée EN FRANÇAIS (« b + 0,5 ») dans CHAQUE champ numérique de chaque module (depuis la note neuve
   et la fin de chaque cas de référence ; un champ répété ne compte qu'une fois), l'écran relu — et la note PDF pour la
   première saisie de chaque champ ; le Prix des grues avec son carnet (sans lui, aucun champ) ;
4. les REFUS provoqués : « −20,5 » et « 1234567,5 » dans chaque champ numérique, « 2,5 », « −3 » et « 1234567 » dans
   chaque champ entier (lot DH, étape 5 : « −20 » n'avait pas de décimale, un refus qui répète la saisie au point se
   lisait juste ; une valeur au-delà d'un maximum n'était jamais tapée) ; et « −20,5 », « 1234567,5 » dans chaque champ de nombre
   des bibliothèques (24/12/2026) ;
5. les états PROVOQUÉS (``PROVOQUES``) : soudures (plan K4.1) — « ELS bureau k = … » (« C1 en ELS », bouton « k Eurocode » :
   la ligne des lectures comparées), une gorge de 2,5 mm, des tronçons de 37,5 mm, une pénétration de 6,125 mm (écran et
   note), une note abîmée (g = 9,8 N/kg) ; et (vérification du plan de l'étape 3, constat C1) les états que les cas
   n'atteignent pas, chacun avec un nombre DÉCIMAL là où le corpus n'a que des entiers (``soudures_provoquees``) : un
   recouvrement de 37,5 mm, deux plats symétriques avec N = 5,5 kN, une passe d'un trait de 500,5 mm, la pleine
   pénétration en service, une note abîmée (γM2 = 0,95 ; des tronçons n = 1,5) ; plancher (plan K4.2) — le champ
   « Parts C.1 » tapé à la française (« 0:0,5 ; 1:0,25 ») : un REFUS est une faute de la classe.
6. LA GARDE DES DÉSIGNATIONS (lot DH, étape 4, tête — T4, K4.7 ; décision du bureau du 19/12/2026) : une désignation de
   profilé s'écrit « CHS 114,3×6,3 » (``acier.profiles.designation.ecrite``) ; « x » entre deux chiffres (« IPE 750x134 »)
   est une désignation écrite BRUTE, que la règle du point ne voit pas quand le nom n'a pas de décimale. Le motif est
   compté dans tout ce que la garde lit — écran, champs, infobulles, messages, notes — et dans le TEXTE DES OPTIONS des
   menus (``rejeu.options`` : la valeur d'une option garde la clé) et les lignes des sélecteurs, plus des états PROVOQUÉS
   au nom décimal (``PROVOQUES_DESIGNATIONS`` : le flambement et le choix de profilé en CHS 114.3x6.3, un PRS non rond, la
   fiche CHS 114.3x6.3 du catalogue ; ils ne nourrissent que ce compte : leurs nombres au point sont ceux des mêmes
   désignations, que le même écrivain corrige). UN CLIQUET PAR MODULE (``DESIGNATIONS_X`` : les comptes mesurés à la tête
   de l'étape 4) : un compte qui monte rougit ; un compte qui descend fait descendre le cliquet dans le même commit ; le
   cliquet ne remonte jamais au-dessus du plus bas versé (git).
7. LA SECTION QUELCONQUE (lot DH, étape 5, reliquat 52) : ses refus et ses signalements, provoqués par des cotes tapées dans
   l'éditeur (``SECTIONS_PROVOQUEES``) — « épaisseur impossible : t = 5.5 mm ≥ d/2 = 5 mm », « reçu -20 mm » se lisaient à
   la façon de Python.
LE SIGNE MOINS (lot DH, étape 5, reliquat 57) : dans tout ce que la garde lit de l'écran — texte visible, infobulles,
messages, options des menus ; jamais la VALEUR d'un champ, que le clavier écrit « - » —, un nombre négatif porte le signe
« − » : la règle de tests/outils_gardes/regle_signe.py (la même que celle des notes), sans registre : aucune faute.
LA FAÇON DE PYTHON (lot DH, étape 5) : l'exposant (« 1,23457e+06 », la virgule posée après coup le cachait à la règle du point) et la
valeur reçue telle que Python l'écrit (« 'abc' », « list ») — ``FACON_PYTHON``, champs compris, sans registre.
LE JUGE : la règle du point de tests/outils_gardes/regle_point.py — ses marqueurs (§, tableau, fig., expression, classe
de boulon, produit nommé) écrits UNE fois ; tout autre « chiffres.chiffres » est une faute. Les fautes de 38a8e33 sont au
registre (tests/donnees/registres/point_decimal.json) : chacune y porte la correction du plan qui la retirera.

    /usr/bin/python3.12 tests/test_point_decimal.py            (quelques minutes : voir « Durée »)
    /usr/bin/python3.12 tests/test_point_decimal.py profil     (une passe RESTREINTE à des modules ; « bibliotheques »)
"""
import collections
import copy
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from outils_gardes import registre as RG  # noqa: E402
from outils_gardes import regle_point as RP  # noqa: E402
from outils_gardes import regle_signe as RS  # noqa: E402
from outils_gardes import rejeu as RJ  # noqa: E402

NOM = "point_decimal"
OK, KO = [], []
ACTIVATIONS_MAX = 12


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:4000].replace("\n", "\n        | ")))


def cle_faute(module: str, surface: str, ctx: str) -> str:
    """L'identité d'une faute : module, surface et le CONTEXTE du nombre en MOTS — quatre mots avant, trois après (un mot
    coupé par la fenêtre du contexte est ôté), chaque suite de chiffres écrite « # », celles du nombre fautif comprises :
    une valeur qui bouge, un résultat voisin qui change ou gagne un chiffre ne changent pas la faute — c'est la PLACE qui
    est fautive. Une DÉSIGNATION de profilé (« 114.3x6.3 ») : une seule clé par module et surface (K4.7 : une fonction
    les écrit toutes). Ces mots sont ceux de la RÈGLE UNIQUE (``regle_point.identite``) : les gardes des notes
    identifient leurs fautes de même (lot DH, étape 3, P0)."""
    return f"{module} · {surface} · {RP.identite(ctx)}"


# (T4, K4.7) une désignation écrite brute : la lettre « x » entre deux chiffres (« 750x134 », « 114.3x6.3 ») — l'écriture
# du site est « × » (acier.profiles.designation.ecrite)
X_ENTRE_CHIFFRES = re.compile(r"(?<=\d)x(?=\d)")
# (lot DH, étape 5) la FAÇON DE PYTHON que la règle du point ne voit pas : l'exposant (« 1,23457e+06 », la virgule posée après
# coup) et la valeur reçue répétée telle que Python l'écrit (« (reçu : 'abc') », « (reçu : list) »)
FACON_PYTHON = re.compile(r"\d(?:[.,]\d+)?e[+-]\d+|\((?:reçu|saisi)e? ?:? ?(?:'[^']*'|list|dict|str|int|float|bool|NoneType|None|True|False|nan|inf)\)")


class Releve:
    def __init__(self):
        self.fautes = collections.Counter()
        self.exemples = {}                            # clé → le premier cas où la faute se lit
        self.contextes = {}                           # clé → le premier contexte lu, tel quel
        self.lus = 0
        self.x = collections.Counter()                # module → les « x » entre deux chiffres lus (K4.7)
        self.x_ex = {}                                # module → le premier lieu où il se lit
        self.sections = []                            # la Section quelconque : (provoqué, attendu, lu ?, texte)
        self.signes = {}                              # (module, surface, contexte en mots) → le premier lieu (trait d'union)
        self.python = {}                              # (module, surface, contexte en mots) → le premier lieu (``FACON_PYTHON``)

    def signer(self, module: str, ou: str, items):
        """Le signe moins des textes de l'écran (``regle_signe``) : ni la valeur d'un champ, ni la note (son juge la lit) ; et la
        façon de Python (``FACON_PYTHON``), la valeur des champs comprise."""
        for _ch, surface, t in items:
            for m in FACON_PYTHON.finditer(t or "") if surface != "note" else ():
                ctx = t[max(0, m.start() - 40):m.end() + 20]
                self.python.setdefault((module, surface, re.sub(r"\d+", "#", ctx)), f"{ou} · « …{ctx}… »")
            if surface in ("champ", "note"):
                continue
            for i, j in RS.fautes(t):
                ctx = t[max(0, i - 40):j + 20]
                self.signes.setdefault((module, surface, re.sub(r"\d+", "#", ctx)), f"{ou} · « …{ctx}… »")

    def lire(self, module: str, ou: str, items, point: bool = True):
        """``items`` : [(chemin, surface, texte)] ; ``point`` faux : le compte des désignations seul (K4.7). Le signe moins se
        lit toujours."""
        items = list(items)
        self.signer(module, ou, items)
        for _ch, surface, t in items:
            self.lus += 1
            for m in X_ENTRE_CHIFFRES.finditer(t or ""):
                self.x[module] += 1
                self.x_ex.setdefault(module, f"{ou} · {surface} · « …{t[max(0, m.start() - 25):m.end() + 15]}… »")
            if not point:
                continue
            for _n, ctx in RP.fautes(t):
                k = cle_faute(module, surface, ctx)
                self.fautes[k] += 1
                self.exemples.setdefault(k, ou)
                self.contextes.setdefault(k, ctx)

    def lire_reponse(self, module: str, ou: str, rep, prefixe: str, point: bool = True):
        """Une réponse du routeur : ce que l'œil lit (``rejeu.lus``), et le texte des options de ses menus pour le compte des
        désignations seul (K4.7 : la règle du point ne les juge pas)."""
        self.lire(module, ou, RJ.lus(rep, prefixe), point)
        self.lire(module, ou, RJ.options(rep, prefixe), point=False)


def _decimale(champ) -> str:
    """La saisie décimale tapée en français : b + 0,5 (b − 0,5 au-delà du maximum ; 1,5 pour un champ vide)."""
    from api_web import commun as C
    b = C.lire_nombre(champ["valeur"]) if champ["valeur"] else None
    p = 1.5 if b is None else b + 0.5
    mx = C.lire_nombre(champ["max"]) if champ["max"] else None
    mn = C.lire_nombre(champ["min"]) if champ["min"] else None
    if mx is not None and p > mx:
        p = (b if b is not None else mx) - 0.5
    if mn is not None and p < mn:
        p = mn + 0.5
    return C.nb(p, 6)


# les états PROVOQUÉS : (module, cas de départ — None : la note neuve —, chemin, valeur tapée, ce qui est provoqué) ; une
# provocation en PLUSIEURS pas : le chemin est la liste des pas [(chemin, valeur), …] et la valeur None ;
# soudures (plan K4.1) : la ligne des lectures comparées, une gorge sous les 3 mm, des tronçons, une pénétration ;
# plancher (plan K4.2) : le champ « Parts C.1 » tapé à la française (un REFUS est lui-même une faute de la classe)
PROVOQUES = [
    ("soudures", "C1 en ELS", ["methode", "k_eurocode"], "1", "« k Eurocode » (la ligne des lectures comparées)"),
    ("soudures", "soudure discontinue (tronçons)", ["params", "troncons", "l"], "37,5", "tronçons de 37,5 mm"),
    ("soudures", "soudure discontinue (tronçons)", ["params", "a"], "2,5", "gorge de 2,5 mm (sous les 3 mm)"),
    ("soudures", "C3 sur poteau HEA, pénétration partielle", ["params", "p"], "6,125", "pénétration de 6,125 mm"),
    ("plancher", None, ["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25", "« Parts C.1 » tapé à la française"),
    # (constat de relecture du 16/12/2026 : « direction (1.00 ; 0.00) » s'atteint en trois pas — un cordon seul, en ligne)
    # (24/12/2026, CROI-07 : un gabarit n'a plus de charge d'exemple — elle est saisie)
    ("soudures", None, [(["config"], "C2"), (["efforts", "N"], "40"), (["efforts", "M"], "1"), (["params", "deux_cordons"], False)], None,
     "C2, un seul cordon : les cordons alignés et la « direction (…) » de leur axe"),
    ("soudures", None, [(["config"], "C3"), (["efforts", "V"], "60"), (["params", "deux_cordons"], False), (["efforts", "N"], "0")], None,
     "C3, un seul cordon : les cordons alignés et la « direction (…) » de leur axe"),
]


def soudures_provoquees() -> list:
    """[(ce qui est provoqué, état)] : les états des soudures que les cas de référence n'atteignent pas (lot DH, étape 3,
    P7 — constat C1 de la vérification du plan : des formateurs locaux au point, que le corpus ne voyait pas, ses valeurs
    étant entières). Chaque état est écrit par les saisies de l'écran (``api_web.soudures.modifier``), sauf la note abîmée,
    qu'aucune saisie ne fait (un fichier). tests/test_soudures_francais.py en relit les messages du moteur."""
    import copy as _copy
    from acier.soudures import etat as ET_
    from api_web import soudures as S_

    def saisir(e, *pas):
        for ch, v in pas:
            m = S_.modifier(e, ch.split("/"), v)
            assert m is None or "efus" not in str(m), (ch, v, m)
        return e
    out = [("un recouvrement de 37,5 mm (deux cordons sur la même face)",
            saisir(S_._etat_doublon(), ("params/elements/1/y1", "-100"), ("params/elements/1/y2", "-62,5"))),
           ("deux plats symétriques, N = 5,5 kN hors du plan de symétrie",
            saisir(S_.etat_bureau(), ("deux_plats/mode", "symetrie"), ("efforts/Vy", "-65"), ("efforts/N", "5,5"))),
           ("une passe d'un trait de 500,5 mm (haut de 150,5 mm)",
            saisir(S_.etat_bureau(), ("dims/l_haut", "150,5"), ("passes", "continue"), ("efforts/Vy", "-32,5"))),
           ("C7 à pleine pénétration, en service (ELS)",
            saisir(S_.nouvel_etat(), ("config", "C7"), ("params/penetration", "pleine"), ("methode/mode", "els"))),
           # (lot DH, K4.7 — constat 10 de la vérification du plan : les cas des soudures n'avaient aucun profilé au nom
           #  décimal, la garde ne voyait pas un nom écrit au point) un tube, un profilé, un poteau du catalogue
           ("C6 en gabarit, tube CHS 88.9x4", saisir(S_.nouvel_etat(), ("config", "C6"), ("params/profil", "CHS 88.9x4"))),
           ("C5 en gabarit, profilé HD 260x54.1", saisir(S_.nouvel_etat(), ("config", "C5"), ("params/profil", "HD 260x54.1"))),
           ("C3 en gabarit, sur un poteau HD 260x54.1",
            saisir(S_.nouvel_etat(), ("config", "C3"), ("params/poteau_famille", "HD"), ("params/poteau", "HD 260x54.1")))]
    abimee = saisir(S_.nouvel_etat(), ("config", "C1"), ("methode/mode", "els"))
    ET_.cas_actif(abimee)["methode"]["gamma_M2"] = 0.95
    out.append(("note abîmée : γM2 = 0,95", abimee))
    abimee = saisir(S_.nouvel_etat(), ("config", "C3"), ("params/troncons/on", True))
    ET_.cas_actif(abimee)["params"]["troncons"] = {"n": 1.5, "l": 37.5}
    out.append(("note abîmée : des tronçons n = 1,5", abimee))
    return [(q, _copy.deepcopy(e)) for q, e in out]


# (T4, K4.7) les états PROVOQUÉS au nom DÉCIMAL, que les cas n'atteignent pas (vérification du plan de l'étape 4 : le
# flambement et l'écran du choix de profilé n'avaient aucune désignation décimale ; un PRS non rond ; la fiche CHS du
# catalogue) : (module, ce qui est provoqué, les pas — des requêtes de tests/reference_refonte/cas.py). Ils ne nourrissent
# que le compte des désignations (``Releve.x``) : leurs nombres au point sont ceux des mêmes désignations.
PROVOQUES_DESIGNATIONS = [
    ("flambement", "une barre en CHS 114.3x6.3", lambda M: [M.neuf(), M.mod("profil", "CHS 114.3x6.3")]),
    ("profil", "une barre en CHS 114.3x6.3", lambda M: [M.neuf(), M.act("choisir", role="profil", nom="CHS 114.3x6.3")]),
    ("profil", "un PRS non rond (t1 = 12,5 mm)", lambda M: [M.neuf(), M.mod("prs", "prs"), M.mod("prs/t1", "12,5")]),
    ("catalogue", "la fiche CHS 114.3x6.3", lambda M: [M.neuf(), M.act("choisir", role="fiche", nom="CHS 114.3x6.3")]),
]


# (lot DH, étape 5, reliquat 52) la SECTION QUELCONQUE : (ce qui est provoqué, le document de l'éditeur, le geste ou None,
# ce que l'écran doit dire). Un geste est celui de l'éditeur (« agir ») ; sans geste, le document s'ouvre tel quel (une
# adresse enregistrée). Chaque refus répète la saisie par l'écrivain du moteur (acier.ecriture.exacte)
def _doc_section(*objets) -> dict:
    from rdm.section_document import VERSION
    return {"version": VERSION, "objets": [{"id": i + 1, "role": o.pop("role", "plein"), "forme": o.pop("forme"), **o} for i, o in enumerate(objets)]}


def _cote(cle, valeur):
    return {"type": "cote", "cle": cle, "valeur": valeur}


SECTIONS_PROVOQUEES = [
    ("un tube dont l'épaisseur dépasse le rayon", lambda: _doc_section({"forme": {"type": "tube", "d": 10.0, "t": 2.0}}), _cote("1:t", "5,5"),
     "t = 5,5 mm ≥ d/2 = 5 mm"),
    ("un tube enregistré d'épaisseur impossible", lambda: _doc_section({"forme": {"type": "tube", "d": 20.5, "t": 10.25}}), None,
     "t = 10,25 mm ≥ d/2 = 10,25 mm"),
    ("un tube carré trop épais", lambda: _doc_section({"forme": {"type": "tube_rect", "b": 100.5, "h": 50.25, "t": 4.0}}), _cote("1:t", "25,2"),
     "2·t = 50,4 mm ≥ 50,25 mm"),
    ("un secteur dont le rayon intérieur dépasse l'extérieur",
     lambda: _doc_section({"forme": {"type": "secteur", "r_int": 50.5, "r_ext": 20.25, "ouverture": 90.0}}), None,
     "intérieur 50,5 mm ≥ extérieur 20,25 mm"),
    ("un plat de largeur négative", lambda: _doc_section({"forme": {"type": "plat", "b": -20.5, "h": 10.0}}), None, "reçu −20,5 mm"),
    ("une cote hors d'échelle", lambda: _doc_section({"forme": {"type": "plat", "b": 20.0, "h": 10.0}}), _cote("1:b", "12345678901,5"),
     "au plus 1\u202f000\u202f000\u202f000 (reçu 12\u202f345\u202f678\u202f901,5)"),
    ("une cote qui n'est pas un nombre", lambda: _doc_section({"forme": {"type": "plat", "b": 20.0, "h": 10.0}}), _cote("1:b", "deux"),
     "« deux » n'est pas un nombre"),
]


def sections_provoquees() -> list:
    """[(ce qui est provoqué, ce que l'écran doit dire, la réponse)] : l'éditeur de la Section quelconque, par le routeur."""
    from api_web import biblio_sections as BS
    out = []
    for quoi, doc, geste, attendu in SECTIONS_PROVOQUEES:
        prm = {"vue": "calculer", "d": BS.encoder(doc()), "suite": 1}
        if geste is not None:
            prm["agir"] = geste
        out.append((quoi, attendu, RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": "sections", "params": prm})))
    return out


def releve_designations(R: Releve, modules=None) -> None:
    """Les états PROVOQUÉS des désignations (``PROVOQUES_DESIGNATIONS``) : l'écran, ses menus, chaque sélecteur annoncé
    et la note — lus pour le compte des désignations seul."""
    import html as _h
    M = RJ.cas_reference()
    notes = RJ.notes_pdf()
    for cle, quoi, pas in PROVOQUES_DESIGNATIONS:
        if modules is not None and cle not in modules:
            continue
        ou = f"{cle} · {quoi}"
        etat, rep, _reps = RJ.rejouer(cle, pas(M))
        assert rep is not None and rep.get("ok") and not rep.get("message"), (ou, rep and (rep.get("message") or rep.get("erreur")))
        R.lire_reponse(cle, ou, rep, "provoque", point=False)
        for role in list(dict.fromkeys(re.findall(r'data-pk="([^"]+)"', str(rep.get("resultat") or "") + str(rep.get("donnees") or ""))))[:30]:
            s = RJ.req(cle, {"action": "selecteur", "etat": copy.deepcopy(etat), "role": _h.unescape(role)})
            R.lire_reponse(cle, ou, {"html": s.get("html"), "erreur": s.get("erreur")}, f"sel:{role}", point=False)
        if cle in notes:
            R.lire(cle, ou, [(c, "note", t) for c, t in RJ.note(cle, etat)], point=False)


# (les champs qui n'existent qu'avec un choix : le poteau au feu par la formule, les précontraints, le calcul d'une poutre et d'une plaque)
CHOIX_BIBLIOTHEQUES = {("beton", "enrobages"): {"element": "poteau", "feu": "R120", "methode": "formule"}, ("acier", "boulons"): {"mode": "precontraints"},
                       ("autres", "poutres"): {"vue": "calculer", "rig": "libre"}, ("autres", "plaques"): {"vue": "calculer", "mat": "autre"}}


def champs_bibliotheque(bib: str, rub: str, rep) -> list:
    """[(les autres paramètres, le champ)] : chaque champ de nombre d'une rubrique, à sa page d'arrivée et avec ``CHOIX_BIBLIOTHEQUES``."""
    out, vus = [], set()
    for prm in ({}, CHOIX_BIBLIOTHEQUES.get((bib, rub), {})):
        r = RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub, "params": prm}) if prm else rep
        for ch in re.findall(r'<input data-param="([^"]+)" inputmode="decimal"', "".join(v for v in r.values() if isinstance(v, str))):
            if ch not in vus:
                vus.add(ch)
                out.append((prm, ch))
    return out


def releve_complet(R: Releve, modules=None, progres=print) -> None:
    from api_web import registre as REG
    M = RJ.cas_reference()
    notes = RJ.notes_pdf()
    t00 = time.time()
    for cle in [m for m in (modules or REG.cles()) if m in REG.cles()]:
        departs = [("note neuve", None)]
        for case in M.CAS.get(cle, []):
            nom = f"{cle} · {case['nom']}"
            etat, rep, reps = RJ.rejouer(cle, case["pas"])
            for i, r in enumerate(reps[:-1]):
                R.lire(cle, nom, RJ.lus({k: r.get(k) for k in ("message", "erreur")}, f"pas{i}"))
            if rep is None:
                continue
            R.lire_reponse(cle, nom, rep, "fin")
            if not rep.get("ok") or etat is None:
                continue
            tout = "".join(str(rep.get(k) or "") for k in ("donnees", "elements", "resultat", "volets"))
            for k in range(min(tout.count("data-activer="), ACTIVATIONS_MAX)):
                a = RJ.req(cle, {"action": "activer", "etat": copy.deepcopy(etat), "index": k})
                R.lire_reponse(cle, nom, a, f"activer{k}")
            if case.get("selecteurs"):
                roles = list(dict.fromkeys(re.findall(r'data-pk="([^"]+)"', str(rep.get("resultat") or "") + str(rep.get("donnees") or ""))))
                for role in roles[:30]:
                    import html as _h
                    s = RJ.req(cle, {"action": "selecteur", "etat": copy.deepcopy(etat), "role": _h.unescape(role)})
                    R.lire_reponse(cle, nom, {"html": s.get("html"), "erreur": s.get("erreur")}, f"sel:{role}")
            if case["sorte"] == M.REF:
                departs.append((case["nom"], etat))
                if cle in notes:
                    R.lire(cle, nom, [(ch, "note", t) for ch, t in RJ.note(cle, etat)])
        # ---- les saisies tapées en français, et les refus provoqués
        vus = set()
        for nom_d, etat0 in departs:
            base = RJ.req(cle, {"action": "nouveau"} if etat0 is None else {"action": "calculer", "etat": etat0})
            if not base.get("ok"):
                continue
            etat0 = base["etat"]
            for chemin, ch in RJ.champs(base).items():
                g = RJ.gabarit(chemin)
                if ch["verrou"] or g in vus:
                    continue
                vus.add(g)
                essais = ([("2,5", "entier refusé"), ("-3", "entier négatif"), ("1234567", "entier démesuré")] if ch["sorte"] == "entier"
                          else [(_decimale(ch), "décimale"), ("-20,5", "négatif"), ("1234567,5", "démesuré")])
                for valeur, quoi in essais:
                    r = RJ.req(cle, {"action": "modifier", "etat": copy.deepcopy(etat0), "chemin": chemin.split("/"), "valeur": valeur})
                    ou = f"{cle} · saisie {chemin} = « {valeur} » ({quoi}, depuis « {nom_d} »)"
                    R.lire_reponse(cle, ou, r, "saisie")
                    if quoi == "décimale" and cle in notes and r.get("ok") and not r.get("message"):
                        R.lire(cle, ou, [(c, "note", t) for c, t in RJ.note(cle, r["etat"])])
        progres(f"     {cle} : {time.time() - t00:.0f} s")
    # ---- les états PROVOQUÉS (écran, et la note quand la saisie passe) ; un refus d'une saisie à la française : une faute
    for cle, depart, chemin, valeur, quoi in PROVOQUES:
        if modules is not None and cle not in modules:
            continue
        if depart is None:
            etat = RJ.req(cle, {"action": "nouveau"})["etat"]
        else:
            etat, _rep, _ = RJ.rejouer(cle, next(c for c in M.CAS[cle] if c["nom"] == depart)["pas"])
        pas = chemin if valeur is None else [(chemin, valeur)]
        for ch_, v_ in pas:
            r = RJ.req(cle, {"action": "modifier", "etat": etat, "chemin": ch_, "valeur": v_})
            if not r.get("ok") or r.get("message"):
                break
            etat = r.get("etat", etat)
        ou = f"{cle} · {depart or 'note neuve'} + {quoi}"
        R.lire_reponse(cle, ou, r, "provoque")
        if not r.get("ok") or r.get("message"):
            k = f"{cle} · saisie · {quoi} : REFUSÉE"
            R.fautes[k] += 1
            R.exemples.setdefault(k, f"{ou} → {str(r.get('erreur') or r.get('message'))[:150]}")
        elif cle in notes:
            R.lire(cle, ou, [(c, "note", t) for c, t in RJ.note(cle, r["etat"])])
    # la note ABÎMÉE des soudures : un g que l'écran ne propose pas (le refus répète la valeur)
    if modules is None or "soudures" in modules:
        etat, _rep, _ = RJ.rejouer("soudures", next(c for c in M.CAS["soudures"] if c["nom"] == "C1 en ELS")["pas"])
        abimee = copy.deepcopy(etat)
        abimee["cas"][0]["methode"]["g"] = 9.8
        r = RJ.req("soudures", {"action": "calculer", "etat": abimee})
        R.lire_reponse("soudures", "soudures · note abîmée (g = 9,8 N/kg)", r, "abimee")
        # (lot DH, étape 3, P7) les états que les cas n'atteignent pas : écran, et la note quand le calcul passe
        for quoi, etat in soudures_provoquees():
            r = RJ.req("soudures", {"action": "calculer", "etat": etat})
            R.lire_reponse("soudures", f"soudures · {quoi}", r, "provoque")
            if r.get("ok") and not r.get("message"):
                R.lire("soudures", f"soudures · {quoi}", [(c, "note", t) for c, t in RJ.note("soudures", r["etat"])])
    # ---- (T4, K4.7) les états provoqués des désignations : le compte des « x » entre deux chiffres seul
    releve_designations(R, modules)
    # ---- (étape 5, reliquat 52) la Section quelconque : ses refus, ses signalements
    if modules is None or "bibliotheques" in modules:
        for quoi, attendu, r in sections_provoquees():
            R.lire_reponse("bibliothèque autres", f"bibliothèque autres · section quelconque · {quoi}", r, "section")
            t = " ".join(x for _c, _s, x in RJ.lus(r))
            R.sections.append((quoi, attendu, attendu in t, next((x for x in t.split(" ¤ ") if "mpossible" in x or "efus" in x), t)[:300]))
    # ---- les bibliothèques : chaque rubrique (ses défauts), et les cas de la notation de la flèche
    if modules is not None and "bibliotheques" not in modules:
        progres(f"     états provoqués : {time.time() - t00:.0f} s")
        return
    import importlib
    from api_web import routeur as RO
    for bib, mod in RO.BIBLIOTHEQUES.items():
        for rub in importlib.import_module(mod).CLES:
            r = RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub})
            R.lire_reponse(f"bibliothèque {bib}", f"bibliothèque {bib} · {rub}", r, rub)
            # (lot DH, étape 5) … et ses REFUS : « −20,5 » et « 1234567,5 » dans chaque champ de nombre (« ramené dans 20 à 5000 »)
            for prm, ch in champs_bibliotheque(bib, rub, r):
                for valeur in ("-20,5", "1234567,5"):
                    x = RJ.req(None, {"action": "consulter", "bibliotheque": bib, "rubrique": rub, "params": dict(prm, **{ch: valeur})})
                    ou = f"bibliothèque {bib} · {rub} · saisie {ch} = « {valeur} »"
                    R.lire_reponse(f"bibliothèque {bib}", ou, {"message": x.get("message"), "erreur": x.get("erreur")}, rub)
                    # (la page : le signe et la façon de Python ; ses renvois de norme en cellules — « 5.2a » — ne se lisent pas au point)
                    R.lire_reponse(f"bibliothèque {bib}", ou, {k: v for k, v in x.items() if k not in ("params", "fiche", "message")}, rub, point=False)
    with open(os.path.join(RACINE, "tests", "donnees", "barre_extremes_exacts.json"), encoding="utf-8") as f:
        ex = json.load(f)["cas"]
    for k, c in ex.items():
        if k.startswith("bibliotheque/"):
            r = RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": "poutres", "params": c["params"]})
            R.lire_reponse("bibliothèque autres", f"bibliothèque autres · {k}", r, k)
    for prm in ({"a": 4, "b": 1, "t": 200, "bx0": "A", "bxa": "A", "by0": "L", "byb": "L", "g": "w"},
                {"a": 3, "b": 2, "g": "w"}, {"a": 4, "b": 1.5, "t": 10.5, "q": 2.5, "g": "M"}):
        r = RJ.req(None, {"action": "consulter", "bibliotheque": "autres", "rubrique": "plaques", "params": prm})
        R.lire_reponse("bibliothèque autres", f"bibliothèque autres · plaques {prm}", r, "plaques")
    progres(f"     états provoqués et bibliothèques : {time.time() - t00:.0f} s")


# (T4, K4.7) LE CLIQUET DES DÉSIGNATIONS : le nombre de « x » entre deux chiffres lus, module par module — mesuré à la tête de
# l'étape 4 sur cd0250f (une passe complète, 359 s, 782 951 textes lus : 19/12/2026) ; il ne fait que descendre (chaque part
# vide les siens : P8 assemblages et cornière, P9 garde-corps, P10 plancher, P11 catalogue, flambement, profil, bibliothèques)
# (P8, 19/12/2026) la cornière 560 → 0, les assemblages 5 564 → 4 440 : la désignation écrite à l'écriture (R.corn_txt, le
# bandeau « Cornières 2 L… », les propositions, les volets de la cornière), les sélecteurs écrivant leur libellé ; restent les
# menus des profilés et des cornières des assemblages (``commun.choix_groupes`` : chaque option a sa clé pour libellé)
# (réunion B de l'étape 4, 20/12/2026) les assemblages 4 440 → 4 428 : le bloc « À corriger » écrit ses solutions par
# ``designation.ecrite`` (P8, WIP 16) ; le cliquet n'avait pas suivi dans ce commit — 4 428 mesurés sur P8 seule (45b4450)
# comme sur la réunion
# (P9, 22/12/2026) le garde-corps 125 116 → 0 (−125 116) : la désignation écrite au point d'écriture (etat.py, schemas.py, la
# note, l'écran — menus, « plus léger qui tient », lignes du sélecteur par « libelle ») ; les clés restent brutes (passe restreinte
# « garde_corps » : 101 987 textes lus, 0 « x » entre deux chiffres)
# (lot DH, étape 4, P11, 22/12/2026) le catalogue 9 047 → 0, le flambement 2 465 → 0, le choix de profilé 640 → 0, la
# bibliothèque acier 6 → 0, la bibliothèque autres 2 033 → 0 : chaque désignation affichée par ``designation.ecrite`` (écran,
# notes, menus — l'option garde la clé —, lignes des sélecteurs par leur « libelle », boutons de taille de l'éditeur de
# sections, PRS), la clé gardée pour l'état, ``data-choix``, la valeur des menus et le carnet des PRS
# (fusion de l'étape 4, 22/12/2026) les deux parts réunies : chacune n'a baissé que ses modules
# (Traitement de l'étape 4, 22/12/2026 — constat de relecture « gardes » 4) le plancher 180 → 0 : le menu « Section » de la
# fiche d'un répartiteur écrit la désignation (``designation.ecrite``), sa valeur garde la clé
# (lot DH, étape 5, E3, 23/12/2026) les assemblages 4 428 → 0 : leurs menus écrivent la désignation (« L90×90×10 »,
# ``assemblages.libelle_option``), la valeur de l'option garde la clé du catalogue
DESIGNATIONS_X = {
    "assemblages": 0,
    "bibliothèque acier": 0,
    "bibliothèque autres": 0,
    "catalogue": 0,
    "corniere": 0,
    "flambement": 0,
    "garde_corps": 0,
    "plancher": 0,
    "profil": 0,
}

# la règle des désignations sur des textes connus : (texte, « x » comptés)
CAS_X = [("IPE 750x134", 1), ("CHS 114.3x6.3", 1), ("PRS 425x200x8x12.5", 3), ("RHS 50x25x2.5 (froid)", 2), ("CHS 114,3×6,3", 0),
         ("IPE 750×134", 0), ("8×Ø22 · M20 8.8", 0), ("SP 200-4X du catalogue", 0), ("boîte x 3", 0), ("2 x 3", 0), ("L90x90x10", 2)]


def _perimetre_x(modules):
    return (lambda m: True) if modules is None else (lambda m: m.replace("bibliothèque ", "bibliotheques ").split(" ")[0] in modules)


def au_plus_bas_x():
    """``DESIGNATIONS_X`` ramené, module par module, au PLUS BAS qu'il a atteint dans les versions versées de ce fichier
    depuis qu'il le porte (git ; un module absent d'une version y compte 0) ; None : pas encore versé."""
    import ast
    vs = RG.versions(os.path.relpath(os.path.abspath(__file__), RACINE).replace(os.sep, "/"))
    bas = None
    for texte in vs or []:
        try:
            arbre = ast.parse(texte)
        except SyntaxError:
            continue
        for n in arbre.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DESIGNATIONS_X" for t in n.targets):
                x = ast.literal_eval(n.value)
                if x:
                    bas = dict(x) if bas is None else {m: min(c, x.get(m, 0)) for m, c in bas.items()}
    return bas


def controler_designations(R: Releve, modules=None) -> None:
    """Le cliquet des désignations, sur les modules de la passe : un compte qui monte rougit (une désignation écrite brute
    de plus) ; un compte qui descend demande que le cliquet descende dans le même commit ; le cliquet ne remonte jamais
    au-dessus du plus bas versé (git)."""
    dans = _perimetre_x(modules)
    juges = sorted({m for m in R.x if dans(m)} | {m for m in DESIGNATIONS_X if dans(m)})
    print(f"     désignations écrites brutes (« x » entre deux chiffres), par module : "
          + json.dumps({m: R.x.get(m, 0) for m in juges}, ensure_ascii=False, sort_keys=True))
    montes = [(m, R.x.get(m, 0), DESIGNATIONS_X.get(m, 0), R.x_ex.get(m, "")) for m in juges if R.x.get(m, 0) > DESIGNATIONS_X.get(m, 0)]
    chk(f"K4.7 — LE CLIQUET DES DÉSIGNATIONS : aucun module de la passe n'écrit plus de désignations brutes (« x » entre deux "
        f"chiffres, écran, notes, menus, sélecteurs) que son cliquet ({sum(R.x.get(m, 0) for m in juges)} lues)", not montes, montes)
    descendus = [(m, R.x.get(m, 0), DESIGNATIONS_X.get(m, 0)) for m in juges if R.x.get(m, 0) < DESIGNATIONS_X.get(m, 0)]
    chk("K4.7 — un compte qui descend fait descendre son cliquet dans le même commit (DESIGNATIONS_X)", not descendus, descendus)
    bas = au_plus_bas_x()
    if bas is None:
        print("        (le cliquet des désignations n'est pas encore versé : le contrôle « il ne remonte pas » attend son commit)")
    else:
        grandi = sorted((m, c, bas.get(m, 0)) for m, c in DESIGNATIONS_X.items() if c > bas.get(m, 0))
        chk(f"K4.7 — le cliquet des désignations n'a pas grandi au-dessus du plus bas versé (git : {sum(bas.values())})", not grandi, grandi)


def main(argv) -> int:
    t0 = time.time()
    for t, att in RP.CAS:
        vu = [n for n, _ in RP.fautes(t)]
        chk(f"la règle du point : « {t} » → {att or 'aucune faute'}", vu == att, vu)
    for t, att in RS.CAS:
        chk(f"la règle du signe moins : « {t} » → {att}", len(RS.fautes(t)) == att, RS.fautes(t))
    faux_x = [(t, n, len(X_ENTRE_CHIFFRES.findall(t))) for t, n in CAS_X if len(X_ENTRE_CHIFFRES.findall(t)) != n]
    chk(f"la règle des désignations (K4.7) : {len(CAS_X)} textes, chacun compté comme attendu (« IPE 750x134 » 1, « PRS "
        "425x200x8x12.5 » 3, « CHS 114,3×6,3 » 0, « M20 8.8 » 0, « 2 x 3 » 0)", not faux_x, faux_x)
    _r = Releve()
    _r.lire_reponse("essai", "essai", {"html": '<p>IPE 750x134</p><select><option value="CHS 114.3x6.3">CHS 114.3x6.3</option>'
                                               '<option value="IPE 300">IPE 300</option></select>'}, "essai")
    chk("… et elle lit le texte visible ET les options d'un menu (2 désignations brutes ; la valeur d'une option, une clé, "
        "n'est pas lue ; la règle du point ne juge pas les options)", _r.x["essai"] == 2 and not _r.fautes, (_r.x, _r.fautes))
    # mutation : un site rendu brut de plus (« IPE 750x134 ») dans un module à son cliquet → le cliquet rougit
    _m = Releve()
    _m.x.update({"catalogue": DESIGNATIONS_X.get("catalogue", 0)})
    _m.lire("catalogue", "mutation", [("x", "écran", "Fiche IPE 750x134")])
    chk("mutation — un site du catalogue rendu brut (« IPE 750x134 ») de plus : le cliquet des désignations rougit",
        _m.x["catalogue"] > DESIGNATIONS_X.get("catalogue", 0))
    # témoins : le signe — le trait d'union d'un message rougit, la valeur d'un champ et la note n'y entrent pas
    _s = Releve()
    _s.lire("sol", "essai", [("m", "message", "Largeur B : au moins 0,2 (saisi : -20,5)"), ("c", "champ", "-20,5"), ("n", "note", "x = -3")])
    chk("témoin — un refus qui répète « -20,5 » au trait d'union est vu ; la valeur d'un champ et la note ne sont pas lues ici",
        len(_s.signes) == 1 and next(iter(_s.signes))[1] == "message", _s.signes)
    # témoins : la façon de Python — ce que le bois répétait avant l'étape 5, et ce qu'il répète depuis
    _p = Releve()
    _p.lire("bois", "essai", [("m", "message", "La portée L doit rester entre 0,5 et 30 m (reçu : 1,23457e+06)"), ("n", "message", "Le nom (reçu : 'abc')"),
                              ("g", "message", "Les charges : un groupe de champs est attendu (reçu : list)"), ("p", "note", "x = 1e+06")])
    _q = Releve()
    _q.lire("bois", "essai", [("m", "message", "La portée L doit rester entre 0,5 et 30 m (reçu : 1\u202f234\u202f567,5)"), ("n", "message", "Le nom (reçu : « abc »)"),
                              ("g", "message", "un groupe de champs est attendu (reçu : une liste)"), ("e", "écran", "E = 210 000 MPa · 3e couche")])
    chk("témoin — un refus à la façon de Python (« 1,23457e+06 », « 'abc' », « list ») est vu ; « 1 234 567,5 », « « abc » », « une liste » "
        "et « 3e couche » ne le sont pas ; la note a son juge", len(_p.python) == 3 and not _q.python, (_p.python, _q.python))
    R = Releve()
    modules = [a for a in argv if not a.startswith("-")] or None
    releve_complet(R, modules)
    print(f"     {R.lus} textes lus ; {sum(R.fautes.values())} nombres à point en {len(R.fautes)} fautes distinctes")
    # (une passe restreinte — « tests/test_point_decimal.py profil bibliotheques » — ne juge que ses modules)
    dans = None if modules is None else (lambda k: k.split(" · ", 1)[0].replace("bibliothèque ", "bibliotheques ").split(" ")[0] in modules)
    RG.controler(chk, NOM, dict(R.fautes), lambda k: f"{k}   [{R.exemples.get(k, '')[:120]}]", perimetre=dans)
    controler_designations(R, modules)
    chk("LE SIGNE MOINS (reliquat 57) : aucun trait d'union devant un nombre négatif dans un texte de l'écran — texte visible, "
        "infobulles, messages, options —, refus provoqués compris (la règle des notes, tests/outils_gardes/regle_signe.py)",
        not R.signes, "\n".join(f"{k[0]} · {k[1]} · {v}" for k, v in list(R.signes.items())[:40]))
    chk("LA FAÇON DE PYTHON (lot DH, étape 5) : ni exposant (« 1,23457e+06 »), ni valeur reçue telle que Python l'écrit (« 'abc' », « list »), "
        "refus provoqués compris", not R.python, "\n".join(f"{k[0]} · {k[1]} · {v}" for k, v in list(R.python.items())[:40]))
    if modules is None or "bibliotheques" in modules:
        faux = [(q, a, x) for q, a, ok, x in R.sections if not ok]
        chk(f"la Section quelconque (reliquat 52) : ses {len(R.sections)} refus provoqués disent la saisie à la française "
            "(« t = 5,5 mm ≥ d/2 = 5 mm », « reçu −20,5 mm »)", len(R.sections) == len(SECTIONS_PROVOQUEES) and not faux, faux)
    print(f"\nDurée : {time.time() - t0:.1f} s")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info).splitlines()[0][:200] if str(info) else "")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
