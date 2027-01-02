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

LA NOTE SANS LES TAUX (lot DH, étape 3, K2.5 — décision du bureau du 16/12/2026, la réponse 3 du propriétaire :
« Somme sans sa valeur ») : le client MARQUE ses interactions (le contrat : ``acier/note_a3/developpement.py``) —
- chaque ligne d'un RAPPORT Ed/Rd (``RAPPORTS`` : n de 6.2.9.1, n_pl de l'annexe A, η₁ et η₂ de (7.2), η̄₁ et η₃ de
  (7.1)) s'écrit sans sa valeur ;
- chaque formule qui REPREND un rapport (MN,y,Rd et MN,z,Rd, β = 5·n, α d'un tube et (1 − n^1,7) reprennent n ; Cyy,
  Czy, Cyz, Czz reprennent n_pl ; la somme de (7.1) reprend η̄₁ et η₃) s'écrit avec le rapport en QUOTIENT
  (« MN,y,Rd = 151 × (1 − 400/1835)/(1 − 0,5 × 0,2316) ») — le terme repris est reconnu par son symbole ET sa valeur
  (celle que le bloc du rapport, dans la même méthode, a calculée) ;
- la somme d'une interaction (« Σ » : (6.61), (6.62), le critère 6.2.1(5), la flexion déviée, (7.1) ; et celle de (7.2),
  ``a_72_somme``, que seule la note sans les taux écrit, ses η₂ et η₁ en quotient) est comparée à sa limite, la
  relation du MOTEUR (``resultat.tient``) ;
- un renvoi « η… = … (§ n) » qui reprend un rapport l'écrit en quotient ;
- un message du moteur qui DIT un rapport, pour information (``messages_rapport``), n'est pas écrit.

COPIES NOMMÉES : fy/γM0 et fy/γM1 du chapitre des limites (la forme des notes A3 : fy et γ du moteur, la division
écrite et prouvée par l'évaluateur indépendant des tests) ; les grandeurs que le moteur calcule sans les écrire
(``developpement_grandeurs``) et les efforts (``developpement_efforts``), prouvés de même. Chaque autre résultat imprimé est un
résultat que le moteur écrit (``resultat`` d'un bloc ; ``valeur``, ``limite`` et ``taux`` d'une vérification)."""
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from acier import ecriture as EC
from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as SX
from acier.note_a3.developpement import (Developpement, Fin, Interaction, Limite, Sub, SubFixe, SubRapport, SubReprise,
                                         SubSomme, Taux, Texte, renvoi)
from acier.profiles.designation import ecrite
from . import developpement_grandeurs as DG
from . import ecriture as W
from . import formules as FO
from . import parametres as PA
from .resultat import BLOQUE, OK, tient

AME = "ame"                       # le bloc de l'âme (EN 1993-1-5), rendu avec les méthodes
TAUX = "taux"                     # le gabarit du taux d'une vérification : la dernière ligne le remplace
SOMME = "Σ"                       # la somme d'une interaction sans unité (le nom des notes A3 : le joint par éclisses)
LIMITE = "limite"
CLE_LIMITES = "limites"           # la clé du chapitre 1 (``composer.chapitre_limites``)
GABARIT_TAUX_PROPRE = ("a_72",)   # une formule du moteur qui EST le taux (η = (η₂ + 0,8·η₁)/1,4)
# (lot DH, étape 3, K2.5) les gabarits dont le résultat est un RAPPORT Ed/Rd — un taux sans « % » : n = NEd/Npl,Rd
# (6.2.9.1), n_pl = NEd/(NRk/γM1) (annexe A), η₂ = FEd/FRd et η₁ (7.2), η̄₁ = MEd/Mpl,Rd et η₃ = VEd/Vbw,Rd (7.1). La
# note SANS les taux ne les écrit jamais en valeur (le taux de compression « 21,8 % » se lisait dans « n = 0,218 »)
RAPPORTS = frozenset(("e_n", "e_npl", "a_eta1", "a_eta1_M", "a_eta1_N", "a_eta2", "a_eta3", "a_eta1_bar"))
GABARIT_SOMME_72 = "a_72_somme"   # la somme de (7.2), « η₂ + 0,8·η₁ », que la note sans les taux compare à 1,4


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
    d'impression (celle qui décide, puis les méthodes et l'âme) ; ``vues`` : ce que les chapitres avant chacune ont imprimé
    (``_vues``, calculé une fois)."""
    el: dict
    r: dict
    complet: dict
    checks: List[Verification]
    vues: dict = field(default_factory=dict)


def resultat(el: Dict, r: Dict, complet: Dict, choisir: Callable[[Dict, Dict], List[Dict]], premiere: Optional[str] = None) -> Resultat:
    """Le ``Resultat`` d'une barre : ``r`` la vue imprimée (``api_web.profil.vue``), ``complet`` le résultat entier,
    ``choisir(x, v)`` les formules de la vérification ``v`` de la méthode ``x`` à écrire (celles de l'écran), complétées par celles de
    leurs termes (``developpement_grandeurs.completer``) ; ``premiere`` : celle que la note imprime en tête, qui décide — un renvoi
    « (§ n) » vise toujours un chapitre déjà lu."""
    checks = [Verification(v, k, list(choisir(x, v)))
              for k, x in list(r["methodes"].items()) + [(AME, r["ame"])] for v in x["verifications"]]
    R = Resultat(el, r, complet, sorted(checks, key=lambda c: c.key != premiere))
    DG.completer(R)
    return R


# ------------------------------------------------------------------ l'écriture d'un bloc du moteur
# un indice écrit en ligne, comme les formules des notes A3 (« fy/γM0 », « Nb,z,Rd ») : « N_b,z,Rd » → « Nb,z,Rd »
_SOULIGNE = re.compile(r"(?<=[^\s_])_(?=[^\s_])")
_INDICES = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def notation(texte: str) -> str:
    """Un symbole ou un texte du moteur écrit comme les formules des notes A3 : l'indice en ligne (« σ_adm » →
    « σadm », « m₁ » → « m1 », « λ̄_LT » → « λ̄LT »)."""
    return _SOULIGNE.sub("", str(texte)).translate(_INDICES)


def _gabarit(cle: str) -> tuple:
    """(identifiants, expression, décimales) d'un gabarit du moteur, ou d'une copie nommée de la note (``developpement_grandeurs``)."""
    return DG.GABARITS.get(cle) or FO.GABARITS[cle]


def sub(f: Dict, nom: Optional[str] = None) -> Sub:
    """La substitution d'un bloc du moteur : l'expression de son gabarit, ses termes (symbole, valeur), son résultat et
    son unité — tels que le moteur les écrit (``nom`` : un autre nom pour la ligne)."""
    noms, expression, _nd = _gabarit(f["gabarit"])
    # (lot DH, étape 4, P11 — constat C1) un terme que le moteur NOMME saisi (un plat, la gorge, la hauteur d'un PRS) porte
    # les décimales de la saisie (``ecriture.decimales_terme``, la règle de la fenêtre de l'écran) : « = 1,2 × 278,725 ×
    # 7,1 », jamais « 278,7 » (quatre chiffres significatifs)
    vals = {}
    for k, t in zip(noms, f["termes"]):
        nd = W.decimales_terme(t)
        vals[k] = (notation(t["symbole"]), t["valeur"]) if nd is None else (notation(t["symbole"]), t["valeur"], nd)
    return D.signee(Sub(nom or notation(f["symbole"]), expression, vals, f["resultat"], D.unite(f.get("unite") or "")))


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


def _rapports(R: "Resultat", c: Verification) -> Dict:
    """(K2.5) Les blocs RAPPORTS de la méthode de ``c`` (tous ses blocs de calcul), par (symbole, valeur) : un terme qui
    porte ce symbole ET cette valeur reprend ce rapport."""
    x = R.r["ame"] if c.methode == AME else (R.r["methodes"].get(c.methode) or {})
    out = {}
    for f in x.get("calcul") or ():
        if f["gabarit"] in RAPPORTS:
            out.setdefault((notation(f["symbole"]), f["resultat"]), f)
    return out


def _quotients(R: "Resultat", c: Verification, f: Dict, gabarit: Optional[str] = None) -> Dict:
    """(K2.5) {identifiant du gabarit : la ``Sub`` du rapport} — les termes du bloc ``f`` qui reprennent un rapport."""
    noms = _gabarit(gabarit or f["gabarit"])[0]
    src = _rapports(R, c)
    out = {}
    for ident, t in zip(noms, f["termes"]):
        r = src.get((notation(t["symbole"]), t["valeur"]))
        if r is not None and r is not f:
            out[ident] = sub(r)
    return out


def _marquer(R: "Resultat", c: Verification, f: Dict, s: Sub, somme: bool) -> Sub:
    """(K2.5) La ligne ``s`` du bloc ``f``, marquée pour la note SANS les taux : un rapport (``SubRapport``), une somme
    d'interaction (``SubSomme``), une formule qui reprend un rapport (``SubReprise``) ; sinon telle quelle. Ses trois
    colonnes, avec les taux, sont celles de ``s``."""
    champs = (s.nom, s.template, s.vals, s.res, s.unit, s.nd, getattr(s, "lit", ""))
    if f["gabarit"] in RAPPORTS:
        return SubRapport(*champs)
    q = _quotients(R, c, f)
    if somme:
        return SubSomme(*champs, sans=SX.en_quotient(s, q) if q else None)
    if q:
        return SubReprise(*champs, sans=SX.en_quotient(s, q))
    return s


def _subs(R: "Resultat", c: Verification) -> List[Sub]:
    """Les lignes de calcul d'une vérification, dans l'ordre du moteur : la somme d'une interaction nommée Σ ; le
    taux écrit par sa propre formule n'y est pas (il fait la dernière ligne). Chacune marquée pour la note sans les taux
    (``_marquer``). Une phrase de ``developpement_grandeurs`` (la valeur d'un terme que rien ne calcule) : un ``Texte``."""
    out = []
    for i, f in enumerate(c.blocs):
        if f["gabarit"] == DG.TEXTE:
            out.append(Texte(notation(f["texte"])))
            continue
        if c.active and _taux_propre(c, f):
            continue
        dernier = i == len(c.blocs) - 1
        somme = dernier and interaction(c) and f["resultat"] == c.Ed
        out.append(_marquer(R, c, f, sub(f, SOMME if somme else None), somme))
    return out


def bloc_propre(c: Verification) -> Optional[Dict]:
    """Le bloc de ``c`` dont un gabarit du moteur EST le taux (``GABARIT_TAUX_PROPRE`` : (7.2), « (η2 + 0,8·η1)/1,4 »), ou
    None — UNE fois : la dernière ligne de la note avec les taux (``fin``), la somme et l'interaction de la note sans les
    taux (``somme_72``, ``interaction_sans``) le lisent ici."""
    return next((f for f in c.blocs if _taux_propre(c, f)), None)


def somme_72(R: "Resultat", c: Verification) -> Optional[SubSomme]:
    """(K2.5) La somme de (7.2), « η2 + 0,8·η1 », que seule la note SANS les taux écrit (avec les taux, son taux est la
    dernière ligne) : les termes du bloc du taux (``a_72``), la formule de la somme (``a_72_somme``), η₂ et η₁ en
    quotient ; son résultat est la valeur du moteur (``c.Ed``). None : pas de taux écrit par sa propre formule."""
    propre = bloc_propre(c) if c.active else None
    if propre is None:
        return None
    noms, expression, _nd = FO.GABARITS[GABARIT_SOMME_72]
    g, _d = _membres(c.v)
    s = Sub(g, expression, {k: (notation(t["symbole"]), t["valeur"]) for k, t in zip(noms, propre["termes"])}, c.Ed, "")
    q = _quotients(R, c, propre, GABARIT_SOMME_72)
    return SubSomme(s.nom, s.template, s.vals, s.res, s.unit, s.nd, sans=SX.en_quotient(s, q) if q else None,
                    seulement_sans=True)


def interaction_sans(c: Verification) -> Optional[Interaction]:
    """(K2.5) Ce que la note SANS les taux écrit à la place de la valeur d'une interaction (« Σ ≤ 1 : OK », au
    récapitulatif « Σ » et « 1 ») : sa somme (Σ ; « η2 + 0,8·η1 » pour (7.2)), sa limite, la comparaison du MOTEUR
    (``resultat.tient`` sur son taux). None : ce n'est pas une interaction."""
    if not c.active:
        return None
    if bloc_propre(c) is not None:
        somme = _membres(c.v)[0]
    elif interaction(c):
        somme = SOMME
    else:
        return None
    return Interaction(somme, D.resultat_a3(D.valeur(LIMITE, c.Rd, "", 3)), tient(c.eta))


def fin(c: Verification, subs: List[Sub]) -> Fin:
    """La dernière ligne : η = Ed/Rd, aux membres du critère du moteur — le membre que la ligne d'un chapitre nomme
    plus précisément (« Padm,y » pour « P_adm ») prend son nom ; une interaction : η, qui est la somme Σ ; une somme à sa limite :
    la formule du taux du moteur."""
    quoi = c.v["titre"]
    propre = bloc_propre(c)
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
    subs = [s for s in subs if isinstance(s, Sub)]
    noms = {s.nom for s in subs}

    def precis(sym, val):
        if sym in noms:
            return sym
        return next((s.nom for s in subs if s.nom.startswith(sym + ",") and s.res == val), sym)
    f = D.fin(c, quoi, _parenthese(precis(g, c.Ed)), _parenthese(precis(d, c.Rd)))
    if c.v.get("ed_saisi"):
        # (lot DH, étape 4, R10) l'Ed que le moteur NOMME saisi s'écrit tel que saisi, la ligne du taux le reprend à
        # l'identique : l'écriture unique du gabarit (``D.ed_tel_que_saisi``, que les assemblages appellent aussi)
        f = D.ed_tel_que_saisi(f, c.Ed)
    return f


def limites(R: Resultat) -> List[Limite]:
    """Le chapitre 1 : σadm = fy/s de la méthode ELS (fy nominale) quand elle est imprimée ; fy/γM0 et fy/γM1 — fy
    selon l'épaisseur — quand l'Eurocode 3 est imprimé ou que l'âme a des vérifications."""
    r, el = R.r, R.el
    piece = f"{ecrite(r['profil'])} {el['nuance']}"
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
        # (lot DH, étape 4, P11 — constat C1) l'épaisseur qui donne fy est celle d'un plat SAISI (un PRS : « t = 12,125 mm »,
        # jamais « 12,1 ») ou du catalogue : écrite telle quelle (``acier.ecriture.saisie``, une décimale au moins)
        epais = f", t = {EC.saisie(G['t'], 1)} mm" if G.get("t") else ""
        for usage, cle, nom in (("section", "gamma_M0", "γM0"), ("stabilité", "gamma_M1", "γM1")):
            g_ = G[cle] if cle in G else jeu[cle]
            out.append(Limite(piece + epais, usage, SubFixe("fy/" + nom, "fy/g", dict(fy=("fy", G["fy"], 0), g=(nom, g_, 2)),
                                                            G["fy"] / g_, "N/mm²", 1)))
    return out


def _vues(R: Resultat, jusqua: str) -> tuple:
    """Ce que les chapitres AVANT la vérification ``jusqua`` ont imprimé : (une ligne, et son (nom, résultat) → la clé du
    chapitre qui la calcule, (nom, résultat) d'une limite → « limites », les messages écrits)."""
    if jusqua not in R.vues:
        lignes, msgs = {}, set()
        lims = {(L.sub.nom, D.resultat_a3(L.sub)): CLE_LIMITES for L in limites(R)}
        for c in R.checks:
            R.vues[c.key] = dict(lignes), lims, set(msgs)
            for s in _subs(R, c):
                if isinstance(s, Sub):
                    lignes.setdefault(_cle(s), c.key)
                    lignes.setdefault((s.nom, D.resultat_a3(s)), c.key)
            msgs.update(c.v.get("messages") or ())
    return R.vues[jusqua]


def _egal(s: Sub) -> Optional[str]:
    """L'autre nom de la même grandeur : « Nc,Rd » pour « Npl,Rd = Nc,Rd » ; None pour un calcul."""
    return next(iter(s.vals.values()))[0] if s.template == DG.GABARITS["n_egal"][1] else None


def _repris(s: Sub, sans: bool) -> str:
    """Une grandeur reprise : « Ncr,y = 1 234 kN », « Npl,Rd = Nc,Rd = 1 835 kN » ; sans les taux (K2.5), un rapport l'est en quotient (« npl =
    400/(1835/1) »)."""
    if sans and isinstance(s, SubRapport):
        m = D.colonnes(s)[1]
        return f"{s.nom} {m}" if m else s.nom
    return " = ".join([s.nom, *filter(None, [_egal(s)]), D.resultat_a3(s)])


def _reprise(reprises: List) -> Texte:
    """La ligne des grandeurs reprises : « Ncr,y = 1 234 kN · λ̄y = 0,52 (§⟨E-Nb-y⟩) », un renvoi par chapitre source —
    et son texte dans la note sans les taux, un rapport repris écrit en quotient (K2.5)."""
    par: Dict[str, list] = {}
    for src, s in reprises:
        par.setdefault(src, []).append(s)
    avec, sans = (" ; ".join(" · ".join(_repris(s, x) for s in subs) + f" ({renvoi(src)})" for src, subs in par.items())
                  for x in (False, True))
    return Texte(avec, sans=sans if sans != avec else None)


# (NA4 7/7) COPIE NOMMÉE du message du moteur quand la formule (E.1) est hors domaine (``ec3_deversement.lignes_mcr`` ;
# tests/test_note_a3_relecture.py § 16 la lie au moteur) : la note dit, SOUS Mcr, d'où vient λcr — une ligne au lieu du
# message et de l'hypothèse « Mcr : solveur du module »
MOT_HORS_DOMAINE = "Formule hors domaine : solveur."
LIGNE_SOLVEUR = ("λcr : solveur de déversement (moments réels, hauteur des charges, maintiens) ; formule (E.1) de "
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
    calcul (``blocage``) ; ses formules ; une formule déjà écrite par un chapitre précédent (ou une limite) remplacée par
    la ligne de ses reprises, en tête, quand ce chapitre l'emploie — sauf la dernière, la résistance ; puis ses messages
    qu'aucun chapitre précédent n'a écrits. « Formule hors domaine : solveur. » devient la ligne qui dit, sous Mcr,
    d'où vient λcr (``LIGNE_SOLVEUR``)."""
    vues, lims, msgs = _vues(R, c.key)
    subs = _subs(R, c)
    out, reprises = [], []
    for i, s in enumerate(subs):
        src = (lims.get((s.nom, D.resultat_a3(s))) or vues.get(_cle(s))
               or _egal(s) and vues.get((_egal(s), D.resultat_a3(s)))) if isinstance(s, Sub) else None
        if src is not None and i < len(subs) - 1:
            reprises.append((src, s))
        else:
            out.append(s)
    lus = {t[0] for s in [*out, fin(c, subs).eta] if isinstance(s, Sub) for t in s.vals.values()}
    reprises = [(src, s) for src, s in reprises if {s.nom, _egal(s)} & lus]           # (les autres n'ont servi qu'à leur propre chapitre)
    bl = blocage(R, c)
    textes, dits = [], [s.texte for s in out if isinstance(s, Texte)]     # (un message déjà dit avant la formule qui le reprend)
    for m in c.v.get("messages") or ():
        if m == MOT_HORS_DOMAINE:
            if m not in msgs:
                k = next((i for i, s in enumerate(out) if isinstance(s, Sub) and s.nom == "Mcr"), None)
                if k is None:
                    textes.append(LIGNE_SOLVEUR)
                else:
                    out.insert(k + 1, Texte(LIGNE_SOLVEUR))
            continue
        if m not in msgs and m not in textes and not (bl and m in bl) and not any(notation(m).rstrip(".") in t for t in dits):
            textes.append(m)
    s72 = somme_72(R, c)
    if s72 is not None:                          # (K2.5) la somme de (7.2), sous ses formules (la note sans les taux)
        out.append(s72)
    taits = set(c.v.get("messages_rapport") or ())  # (K2.5) un message qui DIT un rapport : tu sans les taux
    return (([Texte(notation(bl))] if bl else []) + ([_reprise(reprises)] if reprises else []) + out
            + [Texte(message(m), sans="" if m in taits else None) for m in textes])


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
    """Le développement de la vérification ``c`` (contrat : ``acier/note_a3/developpement.py``) ; une interaction
    marquée pour la note sans les taux (K2.5 : ``interaction_sans``)."""
    return Developpement(c.key, ou(R, c), lignes(R, c), fin(c, _subs(R, c)), interaction=interaction_sans(c))
