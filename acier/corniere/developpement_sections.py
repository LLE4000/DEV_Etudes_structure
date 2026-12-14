# -*- coding: utf-8 -*-
"""Les TABLEAUX DES SECTIONS de la cornière d'appui pour la note A3 (NA5, 13/12/2026) — côté moteur, que seule la note
lit (le kit les dessine : ``acier/note_a3/page.TableauCalcul``).

Demande du propriétaire du 13/12/2026 : les chapitres « Section 1 … 4 » et ceux des maxima du congé deviennent DEUX
TABLEAUX, « Aile horizontale » (sections 1 et 2) et « Aile verticale » (sections 3 et 4) — UNE LIGNE PAR COUPE, une
colonne par grandeur, la FORMULE de chaque grandeur dans son en-tête : chaque case se refait à la calculette depuis
l'en-tête et les valeurs de sa ligne (l'évaluateur indépendant des tests le prouve, case par case).

Rien du moteur n'est recalculé : chaque case est une substitution que le moteur écrit (``moteur.verifier(c)["calcul"]``,
``formules.sub``), aux symboles de la note (``developpement._sub``) et renommée au symbole de sa colonne
(« M1 = R·(Xe + Δx) » → « M = R·(bras + Δx) ») — ou une COPIE NOMMÉE (ci-dessous). Pour chaque aile :

- les LIGNES dans l'ordre de l'écran : ses sections, puis le maximum du congé (« ◉ », la marque de la carte de von
  Mises ; en méthode historique une information hors verdict, comme à l'écran) et la section nette (configuration B) ;
- les COLONNES : s et t (la coupe), b quand elle change d'une ligne à l'autre (la section nette), puis le bras de levier,
  ρ et M (la chaîne propre à chaque coupe), W, A, σ, τ, σéq (la coupe) ; le taux η et le verdict ferment la ligne ;
- au-dessus du tableau, les DONNÉES que ses formules lisent et que rien d'autre n'imprime (« X = 75 mm · Δx = 10 mm ·
  R = 35 kN · b = L = 300 mm »), puis la chaîne COMMUNE à toutes ses coupes (Mmax et YH du classeur, X′, Y′, H, le moment
  constant de la configuration B, la largeur b quand a est donnée) — une ligne déjà écrite par un chapitre précédent
  est reprise par son renvoi (« X′ = 85 mm (§ 2) ») ;
- sous le tableau, OÙ est chaque coupe (s et t de chaque section, la distance du maximum au pied du congé, la face du
  trou, les cellules du classeur), puis les lignes propres à une coupe : t(s) au maximum du congé, d0 et bnet.

Des coupes qui ne partagent pas leur chaîne commune, leurs données ou la formule d'une colonne ne partagent pas un
tableau : l'aile en a alors plusieurs (le pivot haut de l'équilibre : la section 3 sous le pivot n'a pas le moment de
la section 4 ; une section nette d'une autre combinaison que les sections).

COPIES NOMMÉES (une formule que le moteur écrit autrement, ou un intermédiaire qu'il ne garde pas ; chacune prouvée par
la case qui l'emploie) :

- ``bras = X − s`` (méthode historique) et ``bras = X′ − s`` (équilibre), aile horizontale : le moteur écrit
  Xe = X − r − e (s = e + r) et Xe+r = X − e (s = e), la même grandeur ; au MAXIMUM du congé, le moteur écrit
  M(s) = R·(X′ − s) : le bras y est une copie (X − s ou X′ − s) et M = R·(bras + Δx) (ou R·bras), la même formule ;
- ``bras = Y − s`` et ``ρ = (bras + Δy)/(YH + Δy)`` (méthode historique, aile verticale) : le moteur écrit
  Ye = Y − e − r, Ye+r = Y − e et ρ3 = (Ye + Δy)/(YH + Δy) ; au maximum du congé, il écrit Hs = Mmax/(YH + Δy) et
  M(s) = Hs·(Y′ − s), qui vaut ρ·Mmax : le bras et ρ y sont des copies ;
- ``N``, ``V`` (équilibre) : les efforts de la coupe que le moteur pose (``verifications[…]["N"]``, ``["V"]``), écrits
  par leur source (« N = R », « V = H », « N = −R », « V = 0 ») ; une valeur sans source connue s'écrit telle quelle ;
- ``sc = haut − c`` (configuration B, sous l'ancrage) : la position du contact au bout libre que le moteur pose
  (``statique`` : s_contact) et lit dans M = H·(sc − s)."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Sub, Texte
from acier.substitution import terme
from . import developpement as DV
from . import formules as FO
from .entree import HISTORIQUE
from .statique import HORIZONTALE, VERTICALE

CLES = {HORIZONTALE: "aile_h", VERTICALE: "aile_v"}
ORDRE = {HORIZONTALE: ("S1", "S2", "max_h"), VERTICALE: ("S3", "S4", "max_v", "nette")}
ETIQUETTES = {"S1": "1", "S2": "2", "S3": "3", "S4": "4", "max_h": "◉", "max_v": "◉", "nette": "nette"}
# l'ordre des colonnes (s, t, b : la coupe ; puis la chaîne propre ; puis la coupe)
COLONNES = ("s", "t", "b", "bras", "ρ", "M", "W", "A", "σ", "τ", "σéq")
LIEUX = ("s", "t", "b")                          # les colonnes sans formule : où est la coupe
COUPE = ("W", "A", "sigma_M", "sigma_MN", "tau_RLt", "tau_VA", "sigma_eq")
LIMITES = ("σadm", "(fy/γM0)")                    # lus au chapitre 1
# les lignes de la chaîne d'un MAXIMUM du congé de la méthode historique que son tableau n'écrit pas : X′ (aile
# horizontale), Y′ et Hs (aile verticale) — le bras et ρ, copies nommées, les remplacent (voir l'en-tête)
REECRITES = ("Xp", "Yp", "H_hist")


def reecrites(res, cle):
    """Les clés de formule du bloc ``cle`` que les tableaux réécrivent par des copies nommées (``REECRITES``) : celles
    d'un maximum du congé en méthode historique ; aucune sinon."""
    return REECRITES if res["mode"] == HISTORIQUE and cle in ("max_h", "max_v") else ()


@dataclass
class Ligne:
    """Une coupe : la vérification du moteur ``v``, ses ``cellules`` (symbole de colonne → ``Sub``), sa chaîne
    (``chaine`` : [(clé de formule, Sub)]), ses lignes propres (``propres`` : t(s), d0, bnet), ses ``donnees`` (symbole
    → (valeur, unité)) et sa dernière ligne (``fin`` : σéq, la limite, η)."""
    v: dict
    cellules: Dict[str, Sub]
    chaine: list
    propres: list
    donnees: Dict[str, tuple]
    fin: object

    @property
    def cle(self):
        return self.v["cle"]

    def signature(self):
        """Ce que deux coupes d'un même tableau partagent : la formule de chaque colonne, la chaîne commune, les
        données (hors b, qui peut devenir une colonne)."""
        cols = tuple((k, _formule(s)) for k, s in self.cellules.items() if k not in LIEUX)
        return (cols, tuple(FO.cle_identique(s) for _k, s in self.chaine),
                tuple(sorted((k, round(float(v[0]), 9)) for k, v in self.donnees.items() if k != "b")))


@dataclass
class Groupe:
    """Un tableau d'une aile : ses ``lignes`` (coupes), ses ``colonnes`` (symboles, dans l'ordre), ses ``donnees``
    (``[(symbole, texte)]`` : « b = L = 300 mm »), ses lignes ``communes`` (Sub ou Texte, reprises comprises), la ligne
    ``lieux`` (sous le tableau) et la combinaison ``ou``."""
    lignes: List[Ligne]
    colonnes: List[str] = field(default_factory=list)
    donnees: List[tuple] = field(default_factory=list)
    communes: list = field(default_factory=list)
    lieux: str = ""
    ou: str = ""


@dataclass
class Aile:
    """Le chapitre d'une aile : sa clé (« aile_h », « aile_v »), l'aile, ses tableaux."""
    cle: str
    aile: str
    groupes: List[Groupe]

    @property
    def lignes(self):
        return [ln for g in self.groupes for ln in g.lignes]


def _formule(s: Sub) -> str:
    """La formule littérale d'une case (l'en-tête de sa colonne) ; vide : une donnée de la ligne (s, t, b)."""
    if not s.template:
        return ""
    return D.colonnes(s)[0].partition(" = ")[2]


def _valeur(nom: str, x: float, unite: str = "mm") -> Sub:
    return Sub(nom, None, {}, x, unite, None)


def _ligne(R, v) -> Ligne:
    """La coupe ``v`` : ses cases, sa chaîne, ses lignes propres, ses données — depuis le bloc de formules du moteur."""
    res = R.res
    hist = res["mode"] == HISTORIQUE
    b = FO.bloc(res, v["cle"])
    cel: Dict[str, Sub] = {"s": _valeur("s", v["s"]), "t": _valeur("t", v["t"]), "b": _valeur("b", v["largeur"])}
    chaine, propres, unites, gardees = [], [], {}, {}
    for f in b["formules"]:
        for t in f["termes"]:
            sym = DV.JEUX.get(DV.notation(t["symbole"]), DV.notation(t["symbole"]))
            unites.setdefault(sym, t["unite"])
        k = f["cle"]
        if k == "taux":
            continue
        brut = FO.sub(f, v["cle"])
        if k == "W" and v["aile"] == HORIZONTALE and res["corniere"]["a"] is not None:
            chaine.append(("largeur", DV._largeur(res, v)))
        if k in ("t_conge", "d0", "b_net"):
            propres.append(DV._sub(brut))
        elif k in ("Xe", "Xer", "Ye", "Yer"):
            x = brut.vals["X" if k in ("Xe", "Xer") else "Y"]
            cel["bras"] = Sub("bras", "X - s", {"X": (DV.notation(x[0]), x[1]), "s": ("s", v["s"])}, brut.res, "mm", 1)
        elif k in ("M_bras_j", "M_bras"):
            cel["M"] = DV._sub(brut, "M", {DV.notation(brut.vals["bras"][0]): "bras"})
        elif k == "rho":
            cel["ρ"] = DV._sub(brut, "ρ", {DV.notation(brut.vals["Yref"][0]): "bras"})
        elif k == "M_rho":
            cel["M"] = DV._sub(brut, "M", {DV.notation(brut.vals["rho"][0]): "ρ"})
        elif k in reecrites(res, v["cle"]):
            gardees[k] = brut                     # (lues par la copie du maximum, ci-dessous)
        elif k == "M_lin":                        # le maximum de l'aile horizontale : M(s) = R·(X′ − s)
            r_ = brut.vals["R"][1]
            if hist:
                x, dx = gardees["Xp"].vals["X"][1], gardees["Xp"].vals["dX"][1]
                bras = x - v["s"]
                cel["bras"] = Sub("bras", "X - s", {"X": ("X", x), "s": ("s", v["s"])}, bras, "mm", 1)
                cel["M"] = DV._signes(Sub("M", "R*(bras + Xj)/1000", {"R": ("R", r_), "bras": ("bras", bras),
                                                                        "Xj": ("Δx", dx)}, brut.res, "kN·m", 3))
            else:
                xp = brut.vals["Xp"][1]
                bras = xp - v["s"]
                cel["bras"] = Sub("bras", "X - s", {"X": ("X′", xp), "s": ("s", v["s"])}, bras, "mm", 1)
                cel["M"] = Sub("M", "R*bras/1000", {"R": ("R", r_), "bras": ("bras", bras)}, brut.res, "kN·m", 3)
        elif k == "M_hist_v":                     # le maximum de l'aile verticale (historique) : Hs·(Y′ − s) = ρ·Mmax
            y, dy = gardees["Yp"].vals["Y"][1], gardees["Yp"].vals["dY"][1]
            yh = next(s for _k, s in chaine if s.nom == "YH").res
            mmax = next(s for _k, s in chaine if s.nom == "Mmax").res
            bras = y - v["s"]
            rho = (bras + dy) / (yh + dy)
            cel["bras"] = Sub("bras", "X - s", {"X": ("Y", y), "s": ("s", v["s"])}, bras, "mm", 1)
            cel["ρ"] = DV._signes(Sub("ρ", "(Yref + Yj)/(YH + Yj)", {"Yref": ("bras", bras), "Yj": ("Δy", dy),
                                                                      "YH": ("YH", yh)}, rho, "", 4))
            cel["M"] = Sub("M", "rho*Mmax", {"rho": ("ρ", rho), "Mmax": ("Mmax", mmax)}, brut.res, "kN·m", 3)
        elif k in ("M_eq_A", "M_sous_pivot_A", "M_bas_B"):
            cel["M"] = DV._sub(brut, "M")
        elif k == "M_angle_B":                    # (configuration B : le moment constant, commun aux coupes)
            chaine.append((k, DV._sub(brut, "M")))
        elif k in COUPE:
            s = DV._sub(brut)
            cel[s.nom] = s
        else:                                     # la chaîne : X′, Y′, YH, Mmax, bras de l'équilibre, ya, H
            chaine.append((k, DV._sub(brut, "bras" if k in ("bras_A", "bras_B") else None)))
    fin = D.fin(DV.Verification(v), DV.QUOI[v["cle"]], "σéq", DV.symbole_limite(res))
    cellules = {k: cel[k] for k in COLONNES if k in cel}
    noms = (set(cellules) - {"b"}) | {s.nom for _k, s in chaine}       # (b : une donnée, sauf quand elle varie)
    donnees: Dict[str, tuple] = {}
    for s in list(cellules.values()) + [fin.eta]:
        for val in s.vals.values():
            if val[0] not in noms and val[0] not in LIMITES and val[0] not in donnees:
                donnees[val[0]] = (val[1], unites.get(val[0], "mm"), val)
    return Ligne(v, cellules, chaine, propres, donnees, fin)


def _source(sym: str, x: float, ln: Ligne, R) -> Optional[str]:
    """La source de N ou V d'une coupe de l'équilibre (copie nommée, voir l'en-tête) : « 0 », « R », « −R », « H »."""
    if x == 0:
        return "0"
    r_ = R.res["efforts"]["R"]
    if x == r_:
        return "R"
    if x == -r_:
        return "−R"
    h = next((s for _k, s in ln.chaine if s.nom == "H"), None)
    if h is not None and abs(x - h.res) <= 1e-12 * max(1.0, abs(x)):
        return "H"
    return None


def _contact(ln: Ligne, R) -> Optional[float]:
    """(Configuration B) La position du contact au bout libre, haut − c (``statique`` : s_contact), quand la chaîne de la
    coupe nomme c (le bras ya − c) ; None sinon."""
    bras = next((s for _k, s in ln.chaine if s.nom == "bras" and "c" in s.vals), None)
    return None if bras is None else R.res["geometrie"]["haut"] - bras.vals["c"][1]


# l'ordre des données d'un tableau : l'effort, les positions, l'épaisseur, la largeur, les efforts de la coupe
ORDRE_DONNEES = ("R", "X", "X′", "Δx", "Y", "Δy", "e", "uV", "sc", "b", "N", "V")


def _donnees(g: Groupe, R) -> List[tuple]:
    """Les données d'un tableau : [(symbole, texte)] — « X = 75 mm », « b = L = 300 mm », « N = R » (et R lui-même
    quand une source le nomme et que rien d'autre ne l'imprime)."""
    ln = g.lignes[0]
    L = R.res["corniere"]["L"]
    donnees = dict(ln.donnees)
    noms = set(g.colonnes) | {s.nom for _k, s in ln.chaine}
    sources = {sym: _source(sym, x, ln, R) for sym, (x, _u, _v) in donnees.items() if sym in ("N", "V")}
    if any(s in ("R", "−R") for s in sources.values()) and "R" not in donnees and "R" not in noms:
        r_ = R.res["efforts"]["R"]
        donnees["R"] = (r_, "kN", ("R", r_))
    out = []
    for sym in sorted(donnees, key=lambda k: ORDRE_DONNEES.index(k) if k in ORDRE_DONNEES else len(ORDRE_DONNEES)):
        x, un, val = donnees[sym]
        if sym == "b" and "b" in g.colonnes:
            continue
        if sources.get(sym) is not None:
            out.append((sym, f"{sym} = {sources[sym]}"))
            continue
        un = D.unite(un or "")
        txt = terme(val)
        if sym == "b" and x == L:
            out.append((sym, f"b = L = {txt} {un}".rstrip()))
        elif sym == "sc" and _contact(ln, R) == x:
            out.append((sym, f"sc = haut − c = {txt} {un}".rstrip()))
        else:
            out.append((sym, f"{sym} = {txt} {un}".rstrip()))
    return out


def _lieu(R, ln: Ligne) -> str:
    """Où est une coupe, pour la ligne sous le tableau : « 1 : s = e + r, t = e (classeur C19 …) »."""
    v = ln.v
    k = v["cle"]
    if k in DV.LIEUX:
        s_txt, t_txt = DV.LIEUX[k]
        quoi = f"{s_txt}, {t_txt}"
    elif k == "nette":
        quoi = f"section nette, face {v['face']} du trou, b = bnet"
    elif v["dans_conge"]:
        quoi = f"maximum du congé, {DV._f(v['recul'])} mm avant son pied"
    elif abs(v["recul"]) < 1e-6:
        quoi = "maximum au pied du congé"
    else:
        quoi = "maximum de l'aile, hors du congé"
    cel = DV._cellules(R.res, k).replace(" · classeur ", "classeur ")
    return f"{ETIQUETTES[k]} : {quoi}" + (f" ({cel})" if cel else "")


def ailes(R) -> List[Aile]:
    """Les deux chapitres des sections (``Aile``), dans l'ordre d'impression ; chaque tableau a ses données, sa chaîne
    commune (reprises comprises : ``vues`` est le registre des lignes déjà écrites, la largeur efficace d'abord) et la
    ligne de ses lieux."""
    par = {c.key: c for c in R.checks if c.active}
    vues: Dict = {}
    for fcle, s in (DV._lignes_bloc(R.res, DV.CLE_LARGEUR) if FO.bloc(R.res, DV.CLE_LARGEUR) else []):
        if fcle in FO.CHAINE:
            vues.setdefault(FO.cle_identique(s), DV.CLE_LARGEUR)
    out = []
    for aile in (HORIZONTALE, VERTICALE):
        cle = CLES[aile]
        lignes = [_ligne(R, par[k].v) for k in ORDRE[aile] if k in par]
        groupes: List[Groupe] = []
        for ln in lignes:
            if groupes and groupes[-1].lignes[0].signature() == ln.signature():
                groupes[-1].lignes.append(ln)
            else:
                groupes.append(Groupe([ln]))
        reprises_ici = set()                          # (une reprise déjà écrite dans ce chapitre ne s'y répète pas)
        for g in groupes:
            bs = {round(float(ln.cellules["b"].res), 9) for ln in g.lignes}
            g.colonnes = [k for k in COLONNES if k in g.lignes[0].cellules and (k != "b" or len(bs) > 1)]
            g.donnees = _donnees(g, R)
            reprises = []
            for fcle, s in g.lignes[0].chaine:
                deja = vues.get(FO.cle_identique(s))
                if deja == cle or FO.cle_identique(s) in reprises_ici:
                    continue                          # (écrite plus haut dans ce chapitre)
                if deja is not None:
                    reprises.append((deja, s))
                    reprises_ici.add(FO.cle_identique(s))
                else:
                    g.communes.append(s)
                    if fcle in FO.CHAINE:
                        vues[FO.cle_identique(s)] = cle
            if reprises:
                g.communes.insert(0, Texte(DV._reprise(reprises)))
            g.lieux = " · ".join(_lieu(R, ln) for ln in g.lignes)
            combis = []
            for ln in g.lignes:
                if ln.v["combinaison"]["libelle"] not in combis:
                    combis.append(ln.v["combinaison"]["libelle"])
            g.ou = " ; ".join(combis)
        out.append(Aile(cle, aile, groupes))
    return out


def chaines(R) -> List[tuple]:
    """``[(clé du chapitre, [(clé de formule, Sub)])]`` : les lignes de chaîne que les tableaux écrivent (pas les
    reprises), pour le registre des reprises du chapitre des ancrages (``developpement._chapitres``)."""
    out = []
    for a in ailes(R):
        ls = []
        for g in a.groupes:
            imprimees = {id(s) for s in g.communes}
            ls += [(fcle, s) for fcle, s in g.lignes[0].chaine if id(s) in imprimees]
        out.append((a.cle, ls))
    return out
