# -*- coding: utf-8 -*-
"""Le développement de chaque vérification d'une BARRE EN ACIER (le choix de profilé) pour la note A3 (contrat :
``acier/note_a3/developpement.py``) — que seule la note lit.

Le moteur écrit lui-même ses formules : chaque vérification nomme les siennes (``v["formules"]`` : des blocs
``{gabarit, symbole, termes, resultat, unite}`` de ``x["calcul"]``), et ``formules.GABARITS`` porte l'expression de
chaque gabarit — la fenêtre de calcul de l'écran les écrit par ``ecriture.py``. Ce fichier les porte au contrat du
gabarit A3, sans rien recalculer :

- une ligne est un bloc du moteur : l'expression de son gabarit (ses identifiants pris dans l'ordre des termes), les
  symboles et les valeurs de ses termes, son résultat et son unité. La NOTE choisit les blocs qu'elle imprime — ceux
  de la fenêtre de calcul de l'écran, sans la ligne du taux (``api_web/profil_resultat.formules_de``) — et les passe
  à ``resultat`` (``choisir``) ;
- les symboles s'écrivent comme les formules des notes A3, l'indice en ligne (``notation`` : « N_b,z,Rd » →
  « Nb,z,Rd », « m₁ » → « m1 ») ; un facteur d'unités (« *1e3 », « /1e5 ») s'imprime « 10³ », « 10⁵ »
  (``acier/note_a3/developpement.dix``) ;
- la dernière ligne : η = Ed/Rd, aux deux membres du critère du moteur (« σ_M ≤ σ_adm,d »), à sa valeur, à sa limite et
  à son taux. Une INTERACTION sans unité à la limite 1 (le critère 6.2.1(5) à la jonction de l'âme, (6.61), (6.62))
  écrit sa somme sur la ligne « Σ = … » (le moteur la nomme « critère » ou « η », le nom du taux de la note), puis
  η, qui EST cette somme (« η = Σ = 156,7 % ») ; une somme à sa limite (η₂ + 0,8·η₁ ≤ 1,4) : la formule du taux du moteur (``a_72``) est la dernière
  ligne ;
- une information à un seul endroit : une ligne identique à une ligne déjà écrite par un chapitre précédent (σadm du
  chapitre des limites ; les facteurs de l'annexe A communs à (6.61) et (6.62) ; l'appui B qui porte les nombres de
  l'appui A) n'est pas réécrite : une ligne de texte en donne la valeur et le NUMÉRO du chapitre qui la calcule
  (« (§ 5) », ``developpement.renvoi``) ; la ligne de la RÉSISTANCE d'un chapitre (la dernière) reste écrite ;
- les messages du moteur d'une vérification suivent ses formules, une seule fois dans la note : un message déjà écrit
  par un chapitre précédent ne l'est pas deux fois ;
- les limites du chapitre 1 : σadm = fy/s (méthode ELS, fy nominale : la grandeur ``sigma_adm`` du moteur), fy/γM0 et
  fy/γM1 (l'Eurocode 3 et l'âme : fy selon l'épaisseur).

COPIES NOMMÉES : fy/γM0 et fy/γM1 du chapitre des limites (la forme des notes A3 : fy et γ du moteur, la division
écrite et prouvée par l'évaluateur indépendant des tests) ; aucune autre — chaque résultat imprimé est un résultat que
le moteur écrit (``resultat`` d'un bloc ; ``valeur``, ``limite`` et ``taux`` d'une vérification)."""
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from acier.formats import F
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Developpement, Fin, Limite, Sub, SubFixe, Taux, Texte, renvoi
from . import formules as FO
from . import parametres as PA
from .resultat import BLOQUE, OK

AME = "ame"                       # le bloc de l'âme (EN 1993-1-5), rendu avec les méthodes
TAUX = "taux"                     # le gabarit du taux d'une vérification : la dernière ligne le remplace
SOMME = "Σ"                       # la somme d'une interaction sans unité (le nom des notes A3 : le joint par éclisses)
LIMITE = "limite"
CLE_LIMITES = "limites"           # la clé du chapitre 1 (``composer.chapitre_limites``)
GABARIT_TAUX_PROPRE = ("a_72",)   # une formule du moteur qui EST le taux (η = (η₂ + 0,8·η₁)/1,4)


@dataclass
class Verification:
    """Une vérification du moteur sous les noms que le contrat du gabarit lit : ``key`` (son identifiant, « H-DEV »,
    « A-L00-F » : unique dans un résultat), ``Ed`` (sa valeur), ``Rd`` (sa limite), ``eta`` (son taux), ``ok`` (son
    statut est « ok »), ``unit`` (« - » sans unité) ; ``active`` : elle a un taux (une vérification non couverte sans
    formule n'en a pas : la note l'écrit sans développement) ; ``methode`` : « historique », « ec3 » ou « ame » ;
    ``blocs`` : ses formules imprimées (la note les choisit), dans l'ordre du moteur."""
    v: dict
    methode: str
    blocs: list = field(default_factory=list)

    @property
    def key(self):
        return self.v["id"]

    @property
    def Ed(self):
        return self.v["valeur"]

    @property
    def Rd(self):
        return self.v["limite"]

    @property
    def eta(self):
        return self.v["taux"]

    @property
    def ok(self):
        return self.v["statut"] == OK

    @property
    def unit(self):
        return self.v["unite"] or "-"

    @property
    def active(self):
        return all(self.v.get(k) is not None for k in ("valeur", "limite", "taux"))


@dataclass
class Resultat:
    """Une barre telle que la note l'imprime : ``el`` (la barre), ``r`` (le résultat du moteur, vu par la méthode que la
    note imprime), ``complet`` (le résultat entier : les deux méthodes) et ses vérifications dans l'ordre
    d'impression (les méthodes, puis l'âme)."""
    el: dict
    r: dict
    complet: dict
    checks: List[Verification]


def blocs_moteur(x: Dict, v: Dict) -> List[Dict]:
    """Les formules d'une vérification ``v`` de la méthode ``x``, dans l'ordre du moteur, sans la ligne du taux (le
    choix par défaut ; la note passe le sien, celui de l'écran)."""
    par = {f["cle"]: f for f in x["calcul"]}
    return [par[k] for k in v["formules"] if par[k]["gabarit"] != TAUX]


def resultat(el: Dict, r: Dict, complet: Optional[Dict] = None,
             choisir: Callable[[Dict, Dict], List[Dict]] = blocs_moteur) -> Resultat:
    """Le ``Resultat`` d'une barre : ``r`` la vue imprimée (``api_web.profil.vue``), ``complet`` le résultat entier."""
    checks = [Verification(v, k, list(choisir(x, v)))
              for k, x in list(r["methodes"].items()) + [(AME, r["ame"])] for v in x["verifications"]]
    return Resultat(el, r, complet or r, checks)


# ------------------------------------------------------------------ l'écriture d'un bloc du moteur
# un indice écrit en ligne, comme les formules des notes A3 (« fy/γM0 », « Nb,z,Rd ») : « N_b,z,Rd » → « Nb,z,Rd »
_SOULIGNE = re.compile(r"(?<=[^\s_])_(?=[^\s_])")
_INDICES = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def notation(texte: str) -> str:
    """Un symbole ou un texte du moteur écrit comme les formules des notes A3 : l'indice en ligne (« σ_adm » →
    « σadm », « m₁ » → « m1 », « λ̄_LT » → « λ̄LT »)."""
    return _SOULIGNE.sub("", str(texte)).translate(_INDICES)


def sub(f: Dict, nom: Optional[str] = None) -> Sub:
    """La substitution d'un bloc du moteur : l'expression de son gabarit, ses termes (symbole, valeur), son résultat et
    son unité — tels que le moteur les écrit (``nom`` : un autre nom pour la ligne)."""
    noms, expression, _nd = FO.GABARITS[f["gabarit"]]
    vals = {k: (notation(t["symbole"]), t["valeur"]) for k, t in zip(noms, f["termes"])}
    return Sub(nom or notation(f["symbole"]), expression, vals, f["resultat"], D.unite(f.get("unite") or ""))


def _cle(s: Sub) -> tuple:
    """Ce qu'une ligne imprime (ses trois colonnes) : deux lignes qui l'impriment à l'identique disent la même chose."""
    return D.colonnes(s)


# ------------------------------------------------------------------ la ligne « où / quoi »
def lieu(v: Dict) -> str:
    """Où une vérification a été trouvée : « x = 3,00 m », « de 0,00 à 3,125 m » ; vide sinon — le texte de l'ÉCRAN
    (``api_web/profil_mots.lieu`` : une source pour la note et l'écran, l'écriture des longueurs du module ; « x = 6,13 m »
    ne s'écrit plus à côté de « L = 6,125 m »). Seule la note lit ce fichier : l'import est fait ici, à l'appel, comme les
    notes des soudures et du bois (le moteur, lui, n'importe pas l'écran)."""
    from api_web import profil_mots as PM
    return PM.lieu(v)


EFFORTS_IMPOSES = {"historique": "efforts imposés de service", "ec3": "efforts imposés de calcul (ELU)",
                   AME: "efforts imposés de calcul (ELU)"}


def ou(R: Resultat, c: Verification) -> str:
    """La ligne « où / quoi » : la combinaison qui gouverne et l'endroit (« G + Q · x = 3,00 m ») ; en efforts imposés,
    leur nature."""
    v = c.v
    morceaux = [t for t in (v.get("combinaison") or "", lieu(v)) if t]
    return " · ".join(morceaux) if morceaux else EFFORTS_IMPOSES[c.methode]


# ------------------------------------------------------------------ les lignes d'un chapitre
def _parenthese(sym: str) -> str:
    """Un membre composé (« η2 + 0,8·η1 ») entre parenthèses, là où il est divisé."""
    return f"({sym})" if any(op in sym for op in (" + ", " − ", " - ")) else sym


def _membres(v: Dict) -> tuple:
    """Les deux membres du critère du moteur (« σ_M ≤ σ_adm,d »), écrits comme la note."""
    g, _, d = (v.get("critere") or "").partition(" ≤ ")
    return notation(g), notation(d)


def interaction(c: Verification) -> bool:
    """La vérification compare-t-elle une somme sans unité à 1 (le critère 6.2.1(5), (6.61), (6.62)) ?"""
    return c.unit == "-" and c.Rd is not None and abs(c.Rd - 1.0) < 1e-12


def _taux_propre(c: Verification, f: Dict) -> bool:
    """Le bloc ``f`` est-il le TAUX de la vérification, écrit par sa propre formule (η = (η₂ + 0,8·η₁)/1,4) ?"""
    return f["gabarit"] in GABARIT_TAUX_PROPRE and f["resultat"] == c.eta


def _subs(c: Verification) -> List[Sub]:
    """Les lignes de calcul d'une vérification, dans l'ordre du moteur : la somme d'une interaction nommée Σ ; le
    taux écrit par sa propre formule n'y est pas (il fait la dernière ligne)."""
    out = []
    for i, f in enumerate(c.blocs):
        if c.active and _taux_propre(c, f):
            continue
        dernier = i == len(c.blocs) - 1
        out.append(sub(f, SOMME if (dernier and interaction(c) and f["resultat"] == c.Ed) else None))
    return out


def fin(c: Verification, subs: List[Sub]) -> Fin:
    """La dernière ligne : η = Ed/Rd, aux membres du critère du moteur — le membre que la ligne d'un chapitre nomme
    plus précisément (« Padm,y » pour « P_adm ») prend son nom ; une interaction : η, qui est la somme Σ ; une somme à sa limite :
    la formule du taux du moteur."""
    quoi = c.v["titre"]
    propre = next((f for f in c.blocs if _taux_propre(c, f)), None)
    if propre is not None:
        g, _d = _membres(c.v)
        eta = Taux("η", sub(propre).template, sub(propre).vals, c.eta, "", -1, c.ok)
        return Fin(quoi, D.valeur(_parenthese(g), c.Ed, "", 3), D.valeur(LIMITE, c.Rd, "", 3), eta)
    if interaction(c):
        # à la limite 1, η EST la somme : la ligne « η = Σ/limite = Σ/1 » n'apprendrait rien (et une somme très petite,
        # « 0,0066 », n'y porterait pas son propre chiffre — l'évaluateur des tests ne la verrait pas fausse)
        return Fin(quoi, D.valeur(SOMME, c.Ed, "", 3), D.valeur(LIMITE, c.Rd, "", 3),
                   Taux("η = " + SOMME, None, {}, c.eta, "", -1, c.ok))
    g, d = _membres(c.v)
    noms = {s.nom for s in subs}

    def precis(sym, val):
        if sym in noms:
            return sym
        return next((s.nom for s in subs if s.nom.startswith(sym + ",") and s.res == val), sym)
    return D.fin(c, quoi, _parenthese(precis(g, c.Ed)), _parenthese(precis(d, c.Rd)))


def limites(R: Resultat) -> List[Limite]:
    """Le chapitre 1 : σadm = fy/s de la méthode ELS (fy nominale) quand elle est imprimée ; fy/γM0 et fy/γM1 — fy
    selon l'épaisseur — quand l'Eurocode 3 est imprimé ou que l'âme a des vérifications."""
    r, el = R.r, R.el
    piece = f"{r['profil']} {el['nuance']}"
    out = []
    h = r["methodes"].get("historique")
    if h and all(k in (h.get("grandeurs") or {}) for k in ("fy", "s", "sigma_adm")):   # (bloquée : aucune limite écrite)
        G = h["grandeurs"]
        out.append(Limite(piece, "méthode ELS, fy nominale",
                          SubFixe("σadm", "fy/s", dict(fy=("fy", G["fy"], 0), s=("s", G["s"], 2)), G["sigma_adm"], "N/mm²", 1)))
    e = (R.complet.get("methodes") or {}).get("ec3")
    if e and (e.get("grandeurs") or {}).get("fy") and ("ec3" in r["methodes"] or r["ame"]["verifications"]):
        G = e["grandeurs"]
        jeu = PA.jeu(el.get("parametres"))
        epais = f", t = {F(G['t'], 1)} mm" if G.get("t") else ""
        for usage, cle, nom in (("section", "gamma_M0", "γM0"), ("stabilité", "gamma_M1", "γM1")):
            g_ = G[cle] if cle in G else jeu[cle]
            out.append(Limite(piece + epais, usage, SubFixe("fy/" + nom, "fy/g", dict(fy=("fy", G["fy"], 0), g=(nom, g_, 2)),
                                                            G["fy"] / g_, "N/mm²", 1)))
    return out


def _vues(R: Resultat, jusqua: str) -> tuple:
    """Ce que les chapitres AVANT la vérification ``jusqua`` ont imprimé : (ligne → clé du chapitre qui la calcule,
    (nom, résultat) d'une limite → « limites », les messages écrits)."""
    lignes, lims, msgs = {}, {}, set()
    for L in limites(R):
        lims[(L.sub.nom, D.resultat_a3(L.sub))] = CLE_LIMITES
    for c in R.checks:
        if c.key == jusqua:
            break
        for s in _subs(c):
            lignes.setdefault(_cle(s), c.key)
        msgs.update(c.v.get("messages") or ())
    return lignes, lims, msgs


def _reprise(reprises: List) -> str:
    """La ligne des grandeurs reprises : « Ncr,y = 1 234 kN · λ̄y = 0,52 (§⟨E-Nb-y⟩) », un renvoi par chapitre source."""
    par: Dict[str, list] = {}
    for src, s in reprises:
        par.setdefault(src, []).append(s)
    return " ; ".join(" · ".join(f"{s.nom} = {D.resultat_a3(s)}" for s in subs) + f" ({renvoi(src)})"
                      for src, subs in par.items())


# (NA4 7/7) COPIE NOMMÉE du message du moteur quand la formule (E.1) est hors domaine (``ec3_deversement.lignes_mcr`` ;
# tests/test_note_a3_relecture.py § 16 la lie au moteur) : la note dit, SOUS Mcr, d'où vient λcr — une ligne au lieu du
# message et de l'hypothèse « Mcr : solveur du module »
MOT_HORS_DOMAINE = "Formule hors domaine : solveur."
LIGNE_SOLVEUR = ("λcr : solveur de déversement du module (moments réels, hauteur des charges, maintiens) ; formule (E.1) de "
                 "l'annexe E ANB hors domaine.")
NON_SAISIS = "Non saisis"         # le début du message du moteur qui donne la borne prudente d'un lieu bloqué (``ame``)


def blocage(R: Resultat, c: Verification) -> Optional[str]:
    """Une vérification de l'âme BLOQUÉE faute d'une donnée (son lieu nomme ce qui ``manque``) : la raison et la borne
    prudente du calcul, en une ligne, les mots du moteur (« Décision impossible : s_s à saisir. Non saisis : s_s = 0,
    c = 0 (borne prudente). ») — écrite dans CHAQUE chapitre bloqué du lieu (NA4 7/7) ; None sinon."""
    if c.methode != AME or c.v.get("statut") != BLOQUE:
        return None
    L = next((L for L in R.r["ame"].get("lieux") or () if c.key in (L.get("verifications") or ())), None)
    if not L or not L.get("manque"):
        return None
    du_lieu = [m for v in R.r["ame"]["verifications"] if v["id"] in L["verifications"] for m in v.get("messages") or ()]
    borne = next((m for m in du_lieu if m.startswith(NON_SAISIS)), None)
    return L["manque"] + (" " + borne if borne else "")


def lignes(R: Resultat, c: Verification) -> list:
    """Les lignes du chapitre de ``c`` : une vérification bloquée faute d'une donnée dit d'abord laquelle et la borne du
    calcul (``blocage``) ; ses formules ; une formule déjà écrite par un chapitre précédent (ou une limite du
    chapitre 1) remplacée par la ligne de ses reprises, en tête — sauf la dernière, la résistance ; puis ses messages
    qu'aucun chapitre précédent n'a écrits. « Formule hors domaine : solveur. » devient la ligne qui dit, sous Mcr,
    d'où vient λcr (``LIGNE_SOLVEUR``)."""
    vues, lims, msgs = _vues(R, c.key)
    subs = _subs(c)
    out, reprises = [], []
    for i, s in enumerate(subs):
        src = lims.get((s.nom, D.resultat_a3(s))) or vues.get(_cle(s))
        if src is not None and i < len(subs) - 1:
            reprises.append((src, s))
        else:
            out.append(s)
    bl = blocage(R, c)
    textes = []
    for m in c.v.get("messages") or ():
        if m == MOT_HORS_DOMAINE:
            if m not in msgs:
                k = next((i for i, s in enumerate(out) if s.nom == "Mcr"), None)
                if k is None:
                    textes.append(LIGNE_SOLVEUR)
                else:
                    out.insert(k + 1, Texte(LIGNE_SOLVEUR))
            continue
        if m not in msgs and m not in textes and not (bl and m in bl):
            textes.append(m)
    return (([Texte(notation(bl))] if bl else []) + ([Texte(_reprise(reprises))] if reprises else []) + out
            + [Texte(message(m)) for m in textes])


# (NA4 7/7) le nom d'un fichier du classeur dans un message du moteur : ses mots dans la note. (Lot DH, K2.4 ; décision du
# 17/12/2026) le nom est remplacé AVEC sa préposition, dans cet ordre : « la feuille S355 de DEVERSEMENT_CAD » s'écrivait
# « … de le classeur du déversement » ; jamais une correction générale « de le → du » (elle toucherait « de le calculer »).
# L'écran garde le message du moteur (l'outil du bureau, qui connaît ce fichier).
CLASSEURS = {"de DEVERSEMENTCAD": "du classeur du déversement", "DEVERSEMENTCAD": "le classeur du déversement"}


def message(m: str) -> str:
    """Un message du moteur tel que la note l'imprime : l'indice en ligne, un fichier du classeur nommé en clair."""
    t = notation(m)
    for k, v in CLASSEURS.items():
        t = t.replace(k, v)
    return t


def developpement(R: Resultat, c: Verification) -> Developpement:
    """Le développement de la vérification ``c`` (contrat : ``acier/note_a3/developpement.py``)."""
    return Developpement(c.key, ou(R, c), lignes(R, c), fin(c, _subs(c)))
