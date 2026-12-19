# -*- coding: utf-8 -*-
"""Le développement de chaque vérification de la CORNIÈRE D'APPUI pour la note A3 (contrat :
``acier/note_a3/developpement.py``) — que seule la note lit.

Le moteur écrit lui-même ses formules : ``moteur.verifier(c)["calcul"]`` rend, par vérification, la chaîne qui mène à
son moment et la coupe, chaque formule avec ses termes et son résultat ; ``formules.py`` en fait des substitutions par
son gabarit (``formules.sub``). Ce fichier les porte au contrat du gabarit A3, sans rien recalculer :

- une vérification (S1 à S4, les maxima du congé, la section nette en B) : toutes les lignes de son bloc, dans l'ordre
  du moteur — la chaîne (positions, bras, H, moment), puis la coupe (t(s), W, A, σ, τ, σéq) —, sa dernière ligne
  η = σéq/σadm (ELS) ou σéq/(fy/γM0) (ELU), aux σéq, limite et taux du moteur (``Verification``) ; la note les imprime
  en UNE LIGNE du tableau de son aile (NA5, 13/12/2026 : ``developpement_sections.py``, qui reprend ces substitutions) ;
- les taux partiels du classeur (σ/σadm, τ/τadm : I31, I34) ne sont pas imprimés : η les borne (σéq ≥ σ et σéq ≥ √3·τ),
  comme dans la note A4 (``formules.TAUX_DETAIL``) ;
- une information à un seul endroit : une ligne de la CHAÎNE d'un chapitre sans verdict identique à une ligne déjà
  écrite par un chapitre précédent (Mmax ou H du chapitre des ancrages, déjà au tableau de l'aile verticale) n'est pas
  réécrite : une ligne de texte en donne la valeur et le NUMÉRO du chapitre qui la calcule (« Mmax = 2,975 kN·m (§ 3) »,
  ``developpement.renvoi``) ;
- les symboles s'écrivent comme les formules des notes A3, l'indice en ligne (``notation`` : « σ_adm » → « σadm »,
  « ρ₃ » → « ρ3 ») ; le bras d'un équilibre se nomme « bras » (le moteur écrit la ligne par son expression,
  « y_a − c »), le moment du maximum de l'aile verticale en B « M(s) » (le moteur l'écrit « M », le nom du terme de σ) ;
- deux chapitres sans verdict : la LARGEUR EFFICACE (quand la largeur d'appui a est donnée : le bloc du moteur) et les
  EFFORTS PAR ANCRAGE (le bloc des ancrages : la traction, N et V par ancrage à l'ELS puis à l'ELU — ou à l'ELU seul —,
  puis l'information sans limite : pression diamétrale, arrachement, compression du mur ou pression sur le support,
  distances aux bords d'une poutre) ;
- les limites du chapitre 1 : σadm = fy/coef et τadm = fy/(√3·coef) à l'ELS, fy/γM0 et fy/(√3·γM0) à l'ELU.

COPIES NOMMÉES (des formules que le moteur applique sans les écrire en ligne ; chaque résultat est la grandeur du
moteur, prouvée par l'évaluateur indépendant des tests) :

- ``τadm = fy/(√3·coef)`` : le moteur écrit τ_adm = σ_adm/√3 (la même grandeur, écrite comme les limites des notes A3,
  depuis fy et le coefficient) ;
- ``C = Mmax/(Y − jeu)`` (méthode historique) : la compression du mur, le couple des ancrages du classeur
  (``ancrages["compression_mur"]``, que le moteur décrit en mots) ;
- ``dsup`` et ``dinf`` (support poutre) : la distance de l'axe d'ancrage le plus proche à chaque bord de la poutre
  (``geometrie["bords_poutre"]``, ``moteur._bords_poutre``) ;
- ``b = min(L ; a + 2·(X′ − r − e))`` (largeur d'appui donnée) : la largeur d'une coupe de l'aile horizontale à la
  position de la charge de sa combinaison (``moteur._contexte.largeur`` ; le chapitre de la largeur efficace donne la
  plus petite des combinaisons)."""
import re
from dataclasses import dataclass
from typing import Dict, List

from acier import ecriture as EC
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Developpement, Limite, Sub, SubFixe, SubLit, Texte, renvoi
from acier.substitution import litteral
from . import formules as FO
from .entree import ELS, HISTORIQUE, POUTRE
from .statique import HORIZONTALE

# l'ordre d'impression des vérifications : celui de l'écran (le bloc « Sections »)
ORDRE = ("S1", "S2", "S3", "S4", "max_h", "max_v", "nette")
CLE_LARGEUR, CLE_ANCRAGES = "largeur_efficace", "ancrages"
# la ligne « où / quoi » d'une section repère : (s, t) écrits par leur définition
LIEUX = {"S1": ("s = e + r", "t = e"), "S2": ("s = e", "t = e + r"), "S3": ("s = e + r", "t = e"), "S4": ("s = e", "t = e + r")}
# ce que la dernière ligne nomme, sans les taux
QUOI = {"S1": "Section 1, aile horizontale", "S2": "Section 2, aile horizontale", "S3": "Section 3, aile verticale",
        "S4": "Section 4, aile verticale", "max_h": "Maximum du congé, aile horizontale",
        "max_v": "Maximum du congé, aile verticale", "nette": "Section nette, aile verticale"}
TITRE_INFORMATION = "En information, sans limite :"
INFOS_ANCRAGES = ("p_diam", "arrachement", "pression_support")    # les formules d'information du bloc des ancrages
TAUX_PARTIELS = ("σ/σ_adm", "τ/τ_adm")          # les taux partiels du classeur (I31, I34), bornés par η : non imprimés


@dataclass
class Verification:
    """Une vérification du moteur (``res["verifications"]``) sous les noms que le contrat du gabarit lit : ``key``,
    ``Ed`` (σéq), ``Rd`` (la limite : σadm à l'ELS, fy/γM0 à l'ELU), ``eta`` (le taux du moteur), ``ok``, ``unit``,
    ``active`` ; ``v`` : la vérification du moteur, telle quelle."""
    v: dict
    active: bool = True
    unit: str = "N/mm²"

    @property
    def key(self):
        return self.v["cle"]

    @property
    def Ed(self):
        return self.v["sigma_eq"]

    @property
    def Rd(self):
        return self.v["sigma_adm"]

    @property
    def eta(self):
        return self.v["taux"]

    @property
    def ok(self):
        return bool(self.v["ok"])


@dataclass
class Resultat:
    """Le résultat du moteur (``res``) et ses vérifications au contrat du gabarit (``checks``), dans l'ordre
    d'impression (``ORDRE``)."""
    res: dict
    checks: list


def resultat(res: Dict) -> Resultat:
    """``Resultat`` de la sortie de ``moteur.verifier``."""
    par = {v["cle"]: v for v in res["verifications"]}
    return Resultat(res, [Verification(par[k]) for k in ORDRE if k in par])


# un indice écrit en ligne, comme les formules des notes A3 (« fy/γM0 », « Fv,Rd ») : « σ_adm » → « σadm »
_SOULIGNE = re.compile(r"(?<=[^\s_])_(?=[^\s_])")
_INDICES = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def notation(texte: str) -> str:
    """Un symbole ou un texte du moteur écrit comme les formules des notes A3 : l'indice en ligne (« σ_adm » →
    « σadm », « ρ₃ » → « ρ3 », « e₁ » → « e1 »)."""
    return _SOULIGNE.sub("", str(texte)).translate(_INDICES)


def _signes(s: Sub) -> Sub:
    """Un terme NÉGATIF qui suit un « + » ou un « − » du gabarit change le signe de l'opération : « 75 + −10 » s'écrit
    « 75 − 10 » (le jeu d'une combinaison « charge à X − 10 ») ; la forme littérale reste celle du moteur
    (« X′ = X + Δx », ``SubLit``) et la forme numérique s'évalue au même résultat."""
    t, vals = s.template, dict(s.vals)
    for k, v in s.vals.items():
        if v[1] >= 0:
            continue
        for op, inverse in ((" + ", " - "), (" - ", " + ")):
            motif = re.compile(re.escape(op) + k + r"(?![A-Za-z0-9_])")
            if motif.search(t):
                t = motif.sub(inverse + k + "_oppose", t)
                vals[k + "_oppose"] = (v[0], -v[1]) + tuple(v[2:])
    if t == s.template:
        return s
    vals = {k: v for k, v in vals.items() if re.search(r"(?<![A-Za-z0-9_])" + k + r"(?![A-Za-z0-9_])", t)}
    return SubLit(s.nom, t, vals, s.res, s.unit, s.nd, litteral(s))


# (NA4 7/7) un symbole pour le jeu de la combinaison : les formules du classeur le nomment Xj, Yj (C14, C17), celles de
# l'équilibre Δx, Δy ; la note écrit Δx, Δy partout (la saisie et le dessin : ± dx, ± dy)
JEUX = {"Xj": "Δx", "Yj": "Δy"}


def _sub(s: Sub, nom: str = None, termes: Dict[str, str] = None) -> Sub:
    """La substitution ``s`` aux symboles de la note (``notation``, le jeu ``JEUX``), renommée ``nom`` s'il est donné,
    ses termes renommés par ``termes`` (symbole → symbole d'une colonne des tableaux des sections, NA5 : « Xe » →
    « bras »), un terme négatif écrit par le signe de son opération (``_signes``) ; un moment qui n'entre que par sa
    valeur absolue (« |M|/W ») s'écrit sans signe, comme la ligne qui le calcule (NA4 7/7 : « M1 = R·Xe = 1,995 », puis
    « |1,995| »)."""
    termes = termes or {}
    vals = {}
    for k, v in s.vals.items():
        sym = JEUX.get(notation(v[0]), notation(v[0]))
        vals[k] = (termes.get(sym, sym),) + tuple(v[1:])
    if "abs(M)" in s.template and "M" in vals and isinstance(vals["M"][1], (int, float)):
        vals["M"] = (vals["M"][0], abs(vals["M"][1])) + tuple(vals["M"][2:])
    return _signes(Sub(nom or notation(s.nom), s.template, vals, s.res, s.unit, s.nd))


def _largeur(res: Dict, v: Dict) -> Sub:
    """La largeur d'une coupe de l'aile horizontale quand la largeur d'appui a est donnée (COPIE NOMMÉE de
    ``moteur._contexte.largeur``) : b = min(L ; a + 2·(X′ − r − e)), à la position X′ de la combinaison qui gouverne
    la coupe — le résultat est la largeur du moteur (``v["largeur"]``)."""
    c, g = res["corniere"], res["geometrie"]
    return _sub(Sub("b", "min(L, a + 2*(Xp - r - e))", {"L": ("L", c["L"]), "a": ("a", c["a"]), "Xp": ("X′", v["combinaison"]["X"]),
                                                       "r": ("r", g["r"]), "e": ("e", g["e"])}, v["largeur"], "mm"))


def _lignes_bloc(res: Dict, cle: str) -> List:
    """``[(clé de la formule, Sub)]`` du bloc ``cle`` du moteur, dans son ordre, sans les taux (la dernière ligne porte
    η ; σ/σadm et τ/τadm sont bornés par η) ; sur l'aile horizontale, quand la largeur d'appui est donnée, la largeur
    de la coupe avant son module (``_largeur``)."""
    b = FO.bloc(res, cle)
    v = next((x for x in res["verifications"] if x["cle"] == cle), None)
    out = []
    for f in (b["formules"] if b else ()):
        if f["cle"] == "taux":
            continue
        if f["cle"] == "W" and v is not None and v["aile"] == HORIZONTALE and res["corniere"]["a"] is not None:
            out.append(("largeur", _largeur(res, v)))
        nom = None
        if f["cle"] in ("bras_A", "bras_B"):
            nom = "bras"
        elif f["cle"] == "M_angle_B" and cle not in FO.MOMENTS_SECTIONS:
            nom = "M(s)"
        out.append((f["cle"], _sub(FO.sub(f, cle), nom)))
    return out


def _chapitres(R: Resultat) -> List:
    """``[(clé du chapitre, [(clé de formule, Sub)])]`` dans l'ordre d'impression : la largeur efficace, les lignes de
    chaîne que les deux tableaux des sections écrivent (NA5 : ``developpement_sections.chaines``), les ancrages."""
    from . import developpement_sections as TB    # (les tableaux des sections lisent ce module)
    out = []
    if FO.bloc(R.res, CLE_LARGEUR) is not None:
        out.append((CLE_LARGEUR, _lignes_bloc(R.res, CLE_LARGEUR)))
    out += TB.chaines(R)
    out.append((CLE_ANCRAGES, _lignes_bloc(R.res, CLE_ANCRAGES)))
    return out


def _reprise(reprises: List) -> str:
    """La ligne des grandeurs reprises : « Mmax = 2,975 kN·m · YH = 77,5 mm (§⟨S3⟩) », un renvoi par chapitre source."""
    par: Dict[str, list] = {}
    for src, s in reprises:
        par.setdefault(src, []).append(s)
    return " ; ".join(" · ".join(f"{s.nom} = {D.resultat_a3(s)}" for s in subs) + f" ({renvoi(src)})"
                      for src, subs in par.items())


def lignes(R: Resultat, cle: str) -> List:
    """Les lignes du chapitre ``cle`` : celles du bloc du moteur, une ligne de la chaîne déjà écrite par un chapitre
    précédent remplacée par la ligne de ses reprises (en tête du chapitre)."""
    vues: Dict = {}
    for k, ls in _chapitres(R):
        if k == cle:
            out, reprises = [], []
            for fcle, s in ls:
                if fcle in FO.CHAINE and FO.cle_identique(s) in vues:
                    reprises.append((vues[FO.cle_identique(s)], s))
                else:
                    out.append(s)
            return ([Texte(_reprise(reprises))] if reprises else []) + out
        for fcle, s in ls:
            if fcle in FO.CHAINE:
                vues.setdefault(FO.cle_identique(s), k)
    raise KeyError(cle)


def _f(x) -> str:
    """Un nombre comme les lignes l'impriment (quatre chiffres significatifs)."""
    return D.fmt(x)


def _cellules(res: Dict, cle: str) -> str:
    """« · classeur C19 C35 … » : les cellules du classeur P8 des formules imprimées d'un bloc (méthode historique ;
    pas celles des taux partiels, que la note n'imprime pas)."""
    b = FO.bloc(res, cle)
    cel: List[str] = []
    for f in (b["formules"] if b else ()):
        if f.get("cellule") and f["symbole"] not in TAUX_PARTIELS and f["cellule"] not in cel:
            cel.append(f["cellule"])
    return (" · classeur " + " ".join(cel)) if cel else ""


def ou(R: Resultat, v: Dict) -> str:
    """La ligne « où / quoi » d'une vérification : le lieu de la coupe, la combinaison qui la gouverne, les cellules du
    classeur (méthode historique) ; « information, hors verdict » pour un maximum du congé de la méthode historique."""
    k = v["cle"]
    if k in LIEUX:
        s_txt, t_txt = LIEUX[k]
        lieu = f"{s_txt} = {_f(v['s'])} mm, {t_txt} = {_f(v['t'])} mm"
    elif k == "nette":
        lieu = f"face {v['face']} du trou, t = e = {_f(v['t'])} mm"
    elif v["dans_conge"]:
        lieu = f"s = {_f(v['s'])} mm, {_f(v['recul'])} mm avant le pied du congé"
    else:
        lieu = f"au pied du congé, s = {_f(v['s'])} mm"
    txt = f"{lieu} · {v['combinaison']['libelle']}{_cellules(R.res, k)}"
    return txt + ("" if v["verdict"] else " · information, hors verdict")


def symbole_limite(res: Dict) -> str:
    """Le symbole de la limite d'une contrainte dans la dernière ligne : σadm à l'ELS, (fy/γM0) à l'ELU."""
    return "σadm" if res["materiau"]["etat_limite"] == ELS else "(fy/γM0)"


def developpement(R: Resultat, c: Verification) -> Developpement:
    """Le développement de la vérification ``c`` (contrat : ``acier/note_a3/developpement.py``) : toutes les lignes de
    son bloc du moteur, sans reprise. La note l'imprime en une LIGNE de son tableau d'aile (NA5 : ``developpement_sections.py``, qui
    en reprend les substitutions) ; l'évaluateur des tests prouve l'un et l'autre."""
    return Developpement(c.key, ou(R, c.v), [s for _k, s in _lignes_bloc(R.res, c.key)],
                         D.fin(c, QUOI[c.key], "σéq", symbole_limite(R.res)))


# ------------------------------------------------------------------ les deux chapitres sans verdict
def ou_largeur(R: Resultat) -> str:
    """La ligne « où / quoi » de la largeur efficace."""
    g = R.res["geometrie"]
    return f"charge de largeur a = {_f(g['a'])} mm, diffusée à 45° jusqu'à la section 1 · {g['combinaison_L_eff']['libelle']}"


def lignes_largeur(R: Resultat) -> List:
    """Les lignes de la largeur efficace (le bloc du moteur), ou [] sans largeur d'appui."""
    return lignes(R, CLE_LARGEUR) if FO.bloc(R.res, CLE_LARGEUR) is not None else []


def ou_ancrages(R: Resultat) -> str:
    """La ligne « où / quoi » des efforts par ancrage."""
    res = R.res
    anc = res["ancrages"]
    z = " · ".join(_f(x) for x in anc["positions_z"])
    return (f"{anc['n']} ancrage{'s' if anc['n'] > 1 else ''} à z = {z} mm du bout de la tranche · "
            f"{anc['combinaison_N']['libelle']}{_cellules(res, CLE_ANCRAGES)}")


def _informations(R: Resultat, ls: List) -> List:
    """Les lignes d'information des ancrages que le bloc du moteur n'écrit pas en formule : la compression du mur
    (configuration A), les distances aux bords d'une poutre (copies nommées, voir l'en-tête)."""
    res = R.res
    c, g, anc = res["corniere"], res["geometrie"], res["ancrages"]
    out = []
    if anc["compression_mur"] is not None:
        if res["mode"] == HISTORIQUE:
            mmax = next(s for s in ls if s.nom == "Mmax")
            out.append(Sub("C", "Mmax*1000/(Y - jeu)", {"Mmax": ("Mmax", mmax.res), "Y": ("Y", c["Y"]),
                                                          "jeu": ("jeu", c["jeu_ancrage"])}, anc["compression_mur"], "kN"))
        else:
            out.append(Texte(f"C = H = {D.resultat_a3(next(s for s in ls if s.nom == 'H'))}, la compression du mur, "
                             f"résultante à yc = {_f(g['yc'])} mm du dessous"))
    if c["support"] == POUTRE:
        b = g["bords_poutre"]
        if res["configuration"] == "A":
            sup, inf = "hsup - (Y + dy)", "hinf + (Y - dy)"
        else:
            sup, inf = "hsup + (Y - dy)", "hinf - (Y + dy)"
        vals = {"hsup": ("hsup", c["support_haut"]), "hinf": ("hinf", c["support_bas"]), "Y": ("Y", c["Y"]), "dy": ("dy", c["dy"])}
        out.append(Sub("dsup", sup, {k: vals[k] for k in ("hsup", "Y", "dy")}, b["haut"], "mm"))
        out.append(Sub("dinf", inf, {k: vals[k] for k in ("hinf", "Y", "dy")}, b["bas"], "mm"))
    return out


def lignes_ancrages(R: Resultat) -> List:
    """Les lignes des efforts par ancrage : le bloc du moteur (la traction, N et V par ancrage, puis l'information sans
    limite), la compression du mur, les distances aux bords d'une poutre. La compression du mur reprend Mmax ou H du
    bloc, même quand leur ligne est un renvoi."""
    bloc = _lignes_bloc(R.res, CLE_ANCRAGES)
    infos = {s.nom for k, s in bloc if k in INFOS_ANCRAGES}
    ls = lignes(R, CLE_ANCRAGES)
    efforts = [x for x in ls if not (isinstance(x, Sub) and x.nom in infos)]
    info = [x for x in ls if isinstance(x, Sub) and x.nom in infos] + _informations(R, [s for _k, s in bloc])
    return efforts + ([Texte(TITRE_INFORMATION)] + info if info else [])


# ------------------------------------------------------------------ le chapitre 1
def limites(R: Resultat) -> List[Limite]:
    """Les limites du chapitre 1 : celles de l'état limite, que le moteur calcule (``materiau``) — à l'ELS σadm = fy/coef
    et τadm = fy/(√3·coef) (copie nommée de σadm/√3), à l'ELU fy/γM0 et fy/(√3·γM0) ; le coefficient à deux
    décimales, la limite à une. Le coefficient de l'ELS est une SAISIE : écrit tel que saisi (``EC.decimales`` :
    « 1,375 », jamais « 1,38 » — lot DH, étape 4, K5.3a) ; γM0 = 1,0 est fixé par le module."""
    res = R.res
    mat, sec = res["materiau"], res["section"]
    piece = f"Cornière {sec['designation']} {mat['nuance']}, e = {_f(res['geometrie']['e'])} mm"
    fy = ("fy", mat["fy"], 0 if float(mat["fy"]).is_integer() else 1)
    if mat["etat_limite"] == ELS:
        k = ("coef", mat["coef"], EC.decimales(mat["coef"], 2, 3))
        return [Limite(piece, "flexion, Von Mises", SubFixe("σadm", "fy/coef", {"fy": fy, "coef": k}, mat["sigma_adm"], "N/mm²", 1)),
                Limite(piece, "cisaillement", SubFixe("τadm", "fy/(sqrt(3)*coef)", {"fy": fy, "coef": k}, mat["tau_adm"], "N/mm²", 1))]
    g = ("γM0", mat["gamma_M0"], 2)
    return [Limite(piece, "flexion, Von Mises", SubFixe("fy/γM0", "fy/g", {"fy": fy, "g": g}, mat["sigma_adm"], "N/mm²", 1)),
            Limite(piece, "cisaillement", SubFixe("fy/(√3·γM0)", "fy/(sqrt(3)*g)", {"fy": fy, "g": g}, mat["tau_adm"], "N/mm²", 1))]
