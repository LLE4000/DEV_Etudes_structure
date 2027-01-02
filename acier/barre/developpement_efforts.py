# -*- coding: utf-8 -*-
"""Les EFFORTS et la FLÈCHE d'une barre chargée, écrits ligne à ligne pour la note A3 (une responsabilité : dire d'où vient chaque
réaction, moment, effort tranchant, force, effort normal et flèche qu'une vérification reprend) — que seule la note lit.

Demande du propriétaire du 02/01/2027 : « il n'y a pas le détail de toutes les lignes de calcul » — la note écrivait « My = 90,1 kNm » sans dire
d'où. Rien ne se décide ici : la valeur est celle du moteur, les lignes la REFONT depuis les charges, et l'évaluateur indépendant des tests les
relit (tests/test_note_a3_substitutions.py).

- une barre ISOSTATIQUE (une travée sur deux appuis et ses débords, une console) : chaque cas de charge par l'équilibre — la réaction
  RA = ΣQ·d/L, puis la coupe M = RA·d − ΣQ·d, V = RA − ΣQ ; Q est la résultante de la part d'une charge, d son bras ;
- une barre HYPERSTATIQUE (travées continues, encastrements) : la valeur de chaque cas vient du calcul de poutre (``rdm/poutres.py`` :
  l'équation des trois moments), la combinaison est écrite ;
- la flèche : celle de chaque cas — sa formule quand c'est un cas d'école lu à son maximum —, puis leur somme."""
import re
from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List, Optional, Tuple

from acier import ecriture as EC
from acier.note_a3.developpement import Limite, Sub, colonnes, juste
from rdm import poutres as PO
from . import combinaisons as CO
from . import developpement_grandeurs as DG
from . import dispositions as DI
from . import moteur as MO
from . import parametres as PA
from . import statique as ST
from .resultat import fr

EPS = 1e-9
# le symbole du moteur → la grandeur à écrire : un moment, un effort tranchant, une force sur l'âme, un effort normal, une flèche
GENRES = {"M_y": "M", "M_Ed": "M", "|M_y|max": "M", "M_y,Ed": "M", "V_z": "V", "V_Ed": "V", "V_z,Ed": "V", "F_Ed": "F", "N_Ed": "N",
          "P": "N", "δ": "f"}
TITRES = {"R": "Réaction en", "M": "Moment à x =", "V": "Effort tranchant à x =", "F": "Force à x =", "N": "Effort normal", "f": "Flèche à x ="}
# … et ce qu'on dit d'un effort nul dans toute la barre
NULS = (("N", "sans charge axiale", ("P", "N_Ed")), ("Mz", "sans charge latérale", ("M_z", "M_z,Ed")), ("My", "", ("M_y", "M_Ed", "M_y,Ed")))
UNITES = {"M": "kN·m", "f": "mm"}
METHODE_SERVICE = "historique"
# la flèche d'une charge, (la formule écrite, son gabarit) : celle d'un cas d'école à son maximum (``rdm.poutres.cas_ecole``) ; sinon, d'une barre
# sur deux appuis, celle d'une charge quelconque à l'abscisse x, et d'une console, celle de son bout libre
FLECHES = {"appuis_q": ("5·q·L⁴/(384·E·I)", "5*Q*L**4*1e3/(384*EI)"), "appuis_P_milieu": ("P·L³/(48·E·I)", "Q*L**3*1e3/(48*EI)"),
           "console_q": ("q·L⁴/(8·E·I)", "Q*L**4*1e3/(8*EI)"), "console_P": ("P·L³/(3·E·I)", "Q*L**3*1e3/(3*EI)"),
           "bi_enc_q": ("q·L⁴/(384·E·I)", "Q*L**4*1e3/(384*EI)"), "bi_enc_P_milieu": ("P·L³/(192·E·I)", "Q*L**3*1e3/(192*EI)"),
           "q_x": ("q·x·(L³ − 2·L·x² + x³)/(24·E·I)", "Q*X*(L**3 - 2*L*X**2 + X**3)*1e3/(24*EI)"),
           "P_x": ("P·a·x′·(L² − a² − x′²)/(6·L·E·I)", "Q*A*X*(L**2 - A**2 - X**2)*1e3/(6*L*EI)"),
           "q_b": ("q·b²·x′·(2·(L² − x′²) − b²)/(24·L·E·I)", "Q*B**2*X*(2*(L**2 - X**2) - B**2)*1e3/(24*L*EI)"),
           "q_ab": ("q·x′·(2·(b² − a²)·(L² − x′²) − b⁴ + a⁴)/(24·L·E·I)", "Q*X*(2*(B**2 - A**2)*(L**2 - X**2) - B**4 + A**4)*1e3/(24*L*EI)"),
           "console_P_a": ("P·a²·(3·L − a)/(6·E·I)", "Q*A**2*(3*L - A)*1e3/(6*EI)"),
           "console_q_ab": ("q·(4·L·(b³ − a³) − b⁴ + a⁴)/(24·E·I)", "Q*(4*L*(B**3 - A**3) - B**4 + A**4)*1e3/(24*EI)")}
LEGENDE_FLECHE = "Flèche : a et b, de la charge à l'appui de son côté ; x′, de la section à l'autre appui."
INTEGREE = "double intégration de M/(E·I)"


@dataclass
class Effort:
    """Une grandeur et son calcul : ``titre`` (« Moment à x = 3,00 m »), ``formule`` (« M = RA·d − ΣQ·d »), ``lignes`` [(le cas ou la
    combinaison, sa substitution)]."""
    titre: str
    formule: str
    lignes: List[Tuple[str, Sub]] = field(default_factory=list)


class Somme:
    """Une somme de produits écrite terme à terme : le signe d'un terme est celui de son opération (« 45 − 22,5 », jamais « 45 + −22,5 »)."""

    _rang = count()                                           # (un nom par valeur, unique : deux sommes s'emboîtent sans se confondre)

    def __init__(self):
        self.gabarit, self.vals = "", {}

    def nom(self, valeur: tuple) -> str:
        k = f"x{next(Somme._rang)}"
        self.vals[k] = valeur
        return k

    def plus(self, *facteurs, suffixe="", signe=1):
        """Ajoute le produit des ``facteurs`` ((symbole, valeur[, décimales]) ; une ``Somme`` : entre parenthèses), suivi de ``suffixe``."""
        noms = []
        for f in facteurs:
            if isinstance(f, Somme):
                noms.append(f"({f.gabarit})")
                self.vals.update(f.vals)
            else:
                signe = -signe if f[1] < 0 else signe
                noms.append(self.nom((f[0], abs(f[1]), *f[2:])))
        return self.terme(signe, "*".join(noms) + suffixe)

    def terme(self, signe, gabarit):
        self.gabarit += ((" + " if signe > 0 else " - ") if self.gabarit else ("" if signe > 0 else "-")) + gabarit
        return self

    @property
    def seule(self) -> bool:
        """Une valeur seule, sans opération : rien à calculer."""
        return self.gabarit.lstrip("-").isidentifier()

    def sub(self, res, unite, avant="", apres="") -> Sub:
        return Sub("", avant + self.gabarit + apres if self.gabarit else None, self.vals, res, unite)


def _donnee(sym: str, v: float) -> tuple:
    """Une valeur SAISIE, avec les décimales de la saisie."""
    return sym, v, EC.decimales(v, 0)


def _parts(ch: Dict, u: float, v: float, bord: bool) -> List[tuple]:
    """La part de la charge ``ch`` entre ``u`` et ``v`` (m) : [(les facteurs de sa résultante Q, un suffixe, son abscisse)] ; ``bord`` : une
    charge ponctuelle posée juste sur ``v`` compte. Un couple n'a pas de résultante."""
    if ch["type"] == "P":
        return [((_donnee("P", ch["v"]),), "", ch["a"])] if u - EPS <= ch["a"] < v - EPS or (bord and abs(ch["a"] - v) <= EPS) else []
    if ch["type"] == "C":
        return []
    a, b = max(ch["a"], u), min(ch["b"], v)
    if b - a <= EPS:
        return []
    poids = ch.get("niveau") == ST.GRAVITE
    if ch["type"] == "q":
        return [((("q", ch["v"]) if poids else _donnee("q", ch["v"]), ("l", b - a)), "", (a + b) / 2)]
    q = [ch["v"] * ((x - ch["a"]) if ch.get("sens", "croissante") == "croissante" else (ch["b"] - x)) / (ch["b"] - ch["a"]) for x in (a, b)]
    bas, haut = min(q, key=abs), max(q, key=abs)
    vers = (2 * b + a) / 3 if abs(q[1]) > abs(q[0]) else (2 * a + b) / 3
    return ([((("q", bas), ("l", b - a)), "", (a + b) / 2)] if abs(bas) > EPS else []) + [((("q", haut - bas), ("l", b - a)), "/2", vers)]


class Statique:
    """La barre chargée telle que le moteur l'a résolue (``moteur._chargee``) : ses cas (l'exploitation coupée travée par travée), leurs
    solutions, ses combinaisons de service et de calcul par leur nom."""

    def __init__(self, barre: Dict):
        self.b = b = barre
        s, P = MO.section_de(b), PA.jeu(b["parametres"])
        self.cas = DI.couper(b, ST.cas_complets(b, s))[0]
        self.EI, self.E, self.Iy = P["E"] * s["Iy"] / 1e9, P["E"], s["Iy"]
        self.sols = ST.resoudre(b, self.cas, self.EI)
        self.pts = ST.ruptures(self.sols)
        dispo, N = DI.chercher(b, self.cas, self.sols), [ST.N_du_cas(c) for c in self.cas]
        self.combs = {}
        for cle, jeu in ((True, lambda: CO.service(self.cas, b["combinaisons"], dispo)), (False, lambda: CO.elu(self.cas, P, b["combinaisons"], dispo))):
            try:
                self.combs[cle] = {c["nom"]: ST.Combinaison(c["nom"], self.sols, c["facteurs"], N, c["ou"]) for c in reversed(jeu())}
            except MO.RE.Refus:                      # (un ψ0 à fournir : la méthode est bloquée, elle n'a pas de combinaison)
                self.combs[cle] = {}
        self.L = ST.longueur(b)
        self.appuis = self.sols[0].appuis if self.sols else []
        self.isostatique = b["modele"] == "console" or len(b["travees"]) == 1 and b["modele"] in PO.MODELES_DEBORDS

    def noms(self, i: int) -> str:
        c = self.cas[i]
        return c["nom"] + (f" ({c['morceau']})" if c.get("morceau") else "")

    def valeur(self, i: int, genre: str, ou, cote: str) -> float:
        """La grandeur du cas ``i`` : la réaction de l'appui ``ou``, ou M, V, f (mm) à l'abscisse ``ou``, du côté ``cote``."""
        if genre == "R":
            return self.sols[i].appuis[ou]["R"]
        if genre == "F":
            return sum(ch["v"] * (1.0 if ch["type"] == "P" else (ch["b"] - ch["a"]) / (1 if ch["type"] == "q" else 2))
                       for ch in self.cas[i].get("charges") or [] if self._force(ch, ou))
        if genre == "N":
            n = ST.N_du_cas(self.cas[i])
            return ST._N_en(n, ou or 0.0, cote == "d")
        e = self.sols[i].evaluer(ou)
        return e["f"] * 1e3 if genre == "f" else e[f"{genre}_{cote}"]

    def _force(self, ch: Dict, x: float) -> bool:
        """La charge ``ch`` est-elle une force concentrée en ``x`` : ponctuelle, ou répartie sur moins que la hauteur de la barre ?"""
        if ch["type"] == "P":
            return abs(ch["a"] - x) < 1e-6
        return ch["type"] in ("q", "tri") and ch.get("niveau") != ST.GRAVITE and abs((ch["a"] + ch["b"]) / 2 - x) < 1e-6 and ch["b"] - ch["a"] < 1.5

    def situer(self, genre: str, val: float, C, v: Dict) -> Optional[tuple]:
        """Où la combinaison ``C`` prend la valeur ``val`` de la vérification ``v`` : (la grandeur, l'appui ou l'abscisse, le côté), au plus
        près du lieu de ``v`` ; None : nulle part (la valeur reste sans sa ligne — un effort nul, une borne)."""
        def egal(x):
            return abs(abs(x) - abs(val)) <= 1e-6 * max(1.0, abs(val))
        if abs(val) <= EPS:
            return None
        x0, tr = v.get("x"), v.get("troncon") or [0.0, self.L]
        if genre == "N":
            lieux = (*((x, "d") for x in [0.0] + C.bornes_N), (x0 or 0.0, "d"), (x0 or 0.0, "g"))
            return next((("N", x, c) for x, c in lieux if egal(C.N_en(x, c == "d"))), None)
        if genre == "f":
            bornes = [0.0] + [a["x"] for a in self.appuis] + [self.L]
            lus = [C.recherche().max_abs("f", a, b, self.pts) for a, b in zip(bornes, bornes[1:]) if b - a > EPS]
            return next((("f", x, "d") for _f, x, f in lus if egal(f * 1e3)), None)
        if genre in "VF":
            for k, a in sorted(enumerate(self.appuis), key=lambda t: abs(t[1]["x"] - (x0 or 0.0))):
                if a["type"] == "appui" and egal(self._comb("R", k, "d", C)) and (x0 is None or abs(a["x"] - x0) < 0.5):
                    return "R", k, "d"
        if genre == "F":
            xs = {ch["a"] if ch["type"] == "P" else (ch["a"] + ch["b"]) / 2 for c in self.cas for ch in c.get("charges") or [] if ch["type"] != "C"}
            return next((("F", x, "d") for x in sorted(xs, key=lambda x: abs(x - (x0 or 0.0))) if egal(self._comb("F", x, "d", C))), None)
        xs = sorted({*ST.sections(self.b, C, self.pts), *tr, *([] if x0 is None else [x0])},
                    key=lambda x: (abs(x - x0) if x0 is not None else not tr[0] <= x <= tr[1], x))
        return next(((genre, x, c) for x in xs for c in "dg" if egal(C.lire(x)[f"{genre}_{c}"])), None)

    def _comb(self, genre: str, ou, cote: str, C) -> float:
        return sum(f * self.valeur(i, genre, ou, cote) for i, f in enumerate(C.facteurs) if f)

    # -------------------------------------------------------- l'écriture
    def coupe(self, x: float, cote: str, genre: str) -> tuple:
        """(la part de la barre gardée [u, v], le rang de l'appui qui y réagit ou None — sans bras, il n'entre pas dans un moment —, le signe du
        côté) : à gauche de la section ; à droite pour une console et au-delà du second appui."""
        xa = [a["x"] for a in self.appuis]
        if self.b["modele"] == "console" or len(xa) > 1 and (x > xa[1] + EPS or abs(x - xa[1]) <= EPS and cote == "d" and self.L > xa[1] + EPS):
            return (x, self.L), None, -1
        return (0.0, x), (0 if x > xa[0] + EPS or cote == "d" and abs(x - xa[0]) <= EPS and genre != "M" else None), 1

    def ligne(self, i: int, genre: str, ou, cote: str) -> Optional[Sub]:
        """Le calcul de la grandeur ``genre`` sous le cas ``i``, par l'équilibre ; None : la valeur est une donnée (une force, un effort normal)."""
        charges, val, S = self.cas[i].get("charges") or [], self.valeur(i, genre, ou, cote), Somme()
        if genre == "R":
            autre = self.appuis[1 - ou]["x"]
            sens = 1 if ou == 0 else -1                       # (le bras, compté vers l'autre appui)
            for ch in charges:
                for fs, suf, xq in _parts(ch, 0.0, self.L, True):
                    S.plus(*fs, ("d", sens * (autre - xq)), suffixe=suf)
                if ch["type"] == "C" and ch["v"]:
                    S.plus(_donnee("C", ch["v"]), signe=-sens)
            if not S.gabarit:
                return None
            L = S.nom(("L", self.b["travees"][0]))
            return S.sub(val, "kN", *(("(", ")/" + L) if " " in S.gabarit else ("", "/" + L)))
        if genre == "N":
            if not self.cas[i].get("suit_le_sens") or not val:
                return None
            g = ST.poids_propre(MO.section_de(self.b))
            k = val / (g * self.L)                            # (1 : verticale ; sin α : inclinée)
            return S.plus(("g", g), ("L", self.L), *([] if abs(k - 1) < EPS else [("sin α", k)])).sub(val, "kN")
        if genre == "f":
            return self._fleche(charges, ou, val)
        if genre == "F":
            return None
        (u, v), appui, sens = self.coupe(ou, cote, genre)
        if appui is not None:
            S.plus(("RA", self.sols[i].appuis[appui]["R"]), *([("d", ou - self.appuis[appui]["x"])] if genre == "M" else []))
        for ch in charges:
            bord = cote == "d" if sens > 0 else cote == "g"
            for fs, suf, xq in _parts(ch, u, v, bord if sens > 0 else True):
                if abs(xq - ou) <= EPS and (genre == "M" or sens < 0 and ch["type"] == "P" and cote == "d"):
                    continue                                  # (un bras nul ; une force posée sur la section, de l'autre côté)
                S.plus(*fs, *([("d", abs(ou - xq))] if genre == "M" else []), suffixe=suf, signe=-1 if genre == "M" or sens > 0 else 1)
            if genre == "M" and ch["type"] == "C" and ch["v"] and (ch["a"] < ou - EPS or cote == "d" and ch["a"] <= ou + EPS) == (sens > 0):
                S.plus(_donnee("C", ch["v"]), signe=sens)
        if S.seule:                                           # (aucune charge avant la section)
            S.plus(("ΣQ", 0.0), signe=-1)
        return S.sub(val, UNITES.get(genre, "kN")) if S.gabarit else None

    def _ecole(self, ch: Dict) -> Optional[Dict]:
        """Le cas d'école d'UNE charge de la barre (``rdm.poutres.cas_ecole``), ou None."""
        return PO.cas_ecole(PO.resoudre(self.b["modele"], self.b["travees"], [dict(ch)], self.EI, debords=tuple((self.b.get("debords") or (0.0, 0.0))[:2])))

    def _formules(self, ch: Dict, x: float) -> List[tuple]:
        """Les formules de la flèche en ``x`` sous la charge ``ch`` : [(la clé de ``FLECHES``, ses distances)] ; une charge répartie que la
        section coupe en a deux ; aucune : un couple, une charge triangulaire, un débord, une barre hyperstatique hors de son cas d'école."""
        ec, L, console = self._ecole(ch), self.L, self.b["modele"] == "console"
        if ec and ec["cle"] in FLECHES and abs(ec["valeurs"].get("x_f", -1.0) - x) <= 1e-6 and (ec["cle"] != "console_P" or abs(ch["a"] - L) <= EPS):
            return [(ec["cle"], {})]
        if not self.isostatique or ch["type"] not in ("P", "q") or any(self.b.get("debords") or ()) or console and abs(x - L) > EPS:
            return []
        a, b = ch["a"], ch.get("b")
        if console:
            return [("console_P_a", {"A": a}) if ch["type"] == "P" else ("console_q_ab", {"A": a, "B": b})]
        if ch["type"] == "P":
            return [("P_x", {"A": a, "X": L - x} if a <= x else {"A": L - a, "X": x})]
        if a <= EPS and b >= L - EPS:
            return [("q_x", {"X": x})]
        cotes = ((a, min(b, x), L - x), (L - b, min(L - a, L - x), x))             # (la part à gauche de la section, vue de A ; à droite, de B)
        return [("q_b", {"B": v, "X": X}) if u <= EPS else ("q_ab", {"A": u, "B": v, "X": X}) for u, v, X in cotes if v - u > EPS]

    def _fleche(self, charges: List[Dict], x: float, val: float) -> Optional[Sub]:
        """La flèche d'un cas, charge par charge ; une barre isostatique dont une charge n'a pas de formule : sa valeur, et d'où elle vient."""
        S, lus = Somme(), [(ch, self._formules(ch, x)) for ch in charges if ch["v"]]
        for ch, formules in lus:
            q = ("q", abs(ch["v"])) if ch.get("niveau") == ST.GRAVITE else _donnee("q", abs(ch["v"]))
            for cle, distances in formules:
                noms = {"Q": S.nom(q), "L": S.nom(("L", self.L)), "EI": S.nom(("E·I", self.EI)),
                        **{n: S.nom(({"A": "a", "B": "b", "X": "x" if cle == "q_x" else "x′"}[n], d)) for n, d in distances.items()}}
                S.terme(ch["v"], re.sub(r"\b(Q|L|EI|A|B|X)\b", lambda m: noms[m.group()], FLECHES[cle][1]))
        s = S.sub(val, "mm")
        if s.template and all(f for _ch, f in lus) and juste(s):
            return s
        return Sub(INTEGREE, None, {}, val, "mm") if self.isostatique and abs(val) > EPS else None

    def combinaison(self, C, genre: str, ou, cote: str) -> Sub:
        """« 1,35 × (2,573 + 22,5) + 1,5 × 37,5 » : les cas de même coefficient ensemble ; un cas nul n'y est écrit qu'auprès d'une valeur
        seule (« 0 + 0 − 5 »)."""
        S, par = Somme(), {}
        vals = {i: self.valeur(i, genre, ou, cote) for i, f in enumerate(C.facteurs) if f}
        reste = sum(C.facteurs[i] * v for i, v in vals.items() if not self.cas[i].get("suit_le_sens"))
        for i, v in vals.items():
            if genre == "N" and self.cas[i].get("suit_le_sens") and reste < -EPS:
                v = -v                                       # (le poids propre prend le sens des autres : ``Combinaison._avec_poids``)
            if abs(v) > EPS:
                par.setdefault(C.facteurs[i], []).append((genre, v))
        for f, vs in par.items():
            if abs(f - 1.0) < 1e-12:
                for v in vs:
                    S.plus(v)
            elif len(vs) == 1:
                S.plus(("γ", f, EC.decimales(f, 0)), vs[0])
            else:
                dedans = Somme()
                for v in vs:
                    dedans.plus(v)
                S.plus(("γ", f, EC.decimales(f, 0)), dedans)
        if S.seule and len(vals) > 1:
            S = Somme()
            for i, v in vals.items():
                f = C.facteurs[i]
                S.plus(*([] if abs(f - 1.0) < 1e-12 else [("γ", f, EC.decimales(f, 0))]), (genre, v if abs(v) > EPS else 0.0))
        tot = C.N_en(ou or 0.0, cote == "d") if genre == "N" else self._comb(genre, ou, cote, C)
        return S.sub(tot, UNITES.get(genre, "kN"))

    def formule(self, genre: str, ou, cote: str, rangs: List[int]) -> str:
        """La formule que les lignes de chaque cas remplissent (une barre hyperstatique : d'où viennent leurs valeurs)."""
        if genre in "FN":
            return ""
        if genre == "f":
            lus = {cle for i in rangs for ch in self.cas[i].get("charges") or [] for cle, _d in self._formules(ch, ou)}
            return "f = " + " + ".join(formule for cle, (formule, _g) in FLECHES.items() if cle in lus) if lus else "ligne élastique de chaque cas"
        if not self.isostatique:
            return ""
        couple = any(ch["type"] == "C" for i in rangs for ch in self.cas[i].get("charges") or [])
        if genre == "R":
            return f"R{self.appuis[ou]['nom']} = ΣQ·d/L" + (" ± C/L" if couple else "")
        _uv, appui, sens = self.coupe(ou, cote, genre)
        nom = f"R{self.appuis[appui]['nom']}" if appui is not None else ""
        if genre == "M":
            return "M = " + (f"{nom}·d − ΣQ·d" if nom else "−ΣQ·d") + (" ± C" if couple else "")
        return "V = " + (f"{nom} − ΣQ" if nom else "−ΣQ" if sens > 0 else "ΣQ")


def _demandes(R) -> List[tuple]:
    """Ce que les vérifications imprimées reprennent : [(la vérification, le symbole du moteur, la valeur)], leurs termes et leur Ed."""
    out = []
    for c in R.checks:
        if c.active:
            ed = (c.v.get("critere") or "").partition(" ≤ ")[0]
            out += [(c, t["symbole"], t["valeur"]) for f in c.blocs for t in f["termes"] if t["symbole"] in GENRES]
            out += [(c, ed, c.Ed)] if ed in GENRES else []
    return out


LEGENDES = (("appuis", "Équilibre : Q, la résultante d'une charge ; d, le bras d'une force."),
            ("console", "Équilibre : Q, la résultante d'une charge ; d, son bras."),
            ("continue", "Les valeurs de chaque cas viennent de l'équation des trois moments ; elles sont dans l'ordre des charges."),
            ("enc_app", "Les valeurs de chaque cas viennent de la rotation nulle à l'encastrement ; elles sont dans l'ordre des charges."),
            ("bi_enc", "Les valeurs de chaque cas viennent des rotations nulles aux encastrements ; elles sont dans l'ordre des charges."))


def efforts(R, fl: Optional[Dict] = None) -> Tuple[List[Effort], Dict, Optional[Statique]]:
    """(les grandeurs à écrire, dans l'ordre où on les calcule : les réactions, les moments, les efforts tranchants, les forces, l'effort normal,
    la flèche ``fl`` que le moteur nomme ; {(la clé d'une vérification, son symbole, sa valeur) : vrai} — celles dont la ligne est écrite ; la
    barre résolue)."""
    barre = R.complet.get("barre")
    if R.el["mode"] != "chargee" or not barre or not barre.get("cas") and not barre.get("poids_propre"):
        return [], {}, None
    from api_web.profil_mots import m                         # (l'écriture des abscisses de l'écran, comme ``developpement.lieu``)
    st = Statique(barre)
    besoins: Dict[tuple, Dict] = {}
    ecrits = {}
    for c, sym, val in _demandes(R):
        C = st.combs[c.methode == METHODE_SERVICE].get(c.v.get("combinaison"))
        ou = st.situer(GENRES[sym], val, C, c.v) if C is not None and val is not None else None
        if ou is not None:
            besoins.setdefault(ou, {})[C.nom] = C
            ecrits[c.key, sym, val] = True
            if GENRES[sym] == "V" and ou[0] == "R":
                besoins[ou].setdefault("V", None)
    fl = fl or {}
    if fl.get("valeur") and fl.get("x") is not None and fl["combinaison"] in st.combs[True]:
        besoins.setdefault(("f", fl["x"], "d"), {})[fl["combinaison"]] = st.combs[True][fl["combinaison"]]
    if st.isostatique:                                        # la réaction que chaque coupe reprend
        for (genre, ou, cote), cs in list(besoins.items()):
            a = st.coupe(ou, cote, genre)[1] if genre in "MV" else None
            if a is not None:
                besoins.setdefault(("R", a, "d"), {}).setdefault("cas", []).extend(C for C in cs.values())
    out: List[Effort] = []
    for (genre, ou, cote), cs in sorted(besoins.items(), key=lambda t: ("RMVFNf".index(t[0][0]), t[0][1], t[0][2])):
        pour, au_v = cs.pop("cas", []), "V" in cs
        cs.pop("V", None)
        rangs = sorted({i for C in [*cs.values(), *pour] for i, f in enumerate(C.facteurs) if f})
        # (deux sections voisines que l'écriture des abscisses confondrait : leurs abscisses au millimètre)
        pareils = [o for g, o, _c in besoins if g == genre and genre not in "RN" and m(o) == m(ou)]
        titre = TITRES[genre] + (f" {st.appuis[ou]['nom']}" if genre == "R" else "" if genre == "N" else f" {m(ou) if len(set(pareils)) < 2 else fr(ou, 3)} m")
        if genre == "N" and len({o for g, o, _c in besoins if g == "N"}) > 1:
            titre += f" à x = {m(ou)} m"
        e = Effort(titre + (", effort tranchant à l'appui" if au_v else ""), st.formule(genre, ou, cote, rangs))
        if st.isostatique or genre in "fN":
            for i in rangs:
                s = st.ligne(i, genre, ou, cote)
                if s is not None:
                    e.lignes.append((st.noms(i), s))
        if genre == "f" and any("E·I" in [v[0] for v in s.vals.values()] for _n, s in e.lignes):
            e.lignes.insert(0, ("E·Iy", Sub("", "E*I/1e5", {"E": ("E", st.E), "I": ("Iy", st.Iy / 1e4)}, st.EI, "kN·m²")))
        for nom, C in cs.items():
            e.lignes.append((nom, st.combinaison(C, genre, ou, cote)))
        if genre == "f" and fl.get("rapport") and ou == fl.get("x"):
            e.lignes.append(("L/f", Sub("", "L*1e3/f", {"L": ("L", fl["L_ref"]), "f": ("f", abs(fl["valeur"]))}, fl["rapport"], "")))
        out.append(e)
    return _reunir(out), ecrits, st


def _reunir(out: List[Effort]) -> List[Effort]:
    """Deux réactions au même calcul (une barre et des charges symétriques) : une seule fois, « Réactions en A et B »."""
    vues: List[Effort] = []
    for e in out:
        imprime = {n: colonnes(s) for n, s in e.lignes}
        a = next((a for a in vues if e.formule and a.titre.startswith("Réaction en ") and e.titre.startswith("Réaction en ")
                  and a.formule[2:] == e.formule[2:] and all(colonnes(s) == imprime.get(n, colonnes(s)) for n, s in a.lignes)), None)
        if a is None:
            vues.append(e)
            continue
        cisaille = any("," in t.titre for t in (a, e))
        a.titre = f"Réactions en {a.formule[1]} et {e.formule[1]}" + (", efforts tranchants aux appuis" if cisaille else "")
        a.formule = f"R{a.formule[1]} = {e.formule}"
        dits = {n for n, _s in a.lignes}
        a.lignes += [(n, s) for n, s in e.lignes if n not in dits]
    return vues


def nuls(R, st: Statique) -> str:
    """Les efforts nuls qu'un calcul de la note reprend, et pourquoi : « N = 0, sans charge axiale ; My = 0 à x = 0,00 m. » ; « » : aucun."""
    from api_web.profil_mots import m
    lus = [(t["symbole"], c.v.get("x")) for c in R.checks if c.active for f in c.blocs for t in f["termes"] if t["valeur"] == 0]
    lus += [(t["symbole"], None) for f in (DG.elastique(R) or ("", []))[1] for t in f["termes"] if t["valeur"] == 0]
    axial = any(abs(C.N_en(x)) > EPS for cs in st.combs.values() for C in cs.values() for x in [0.0, *C.bornes_N])
    out = []
    for nom, raison, symboles in NULS:
        lieux = [x for s, x in lus if s in symboles]
        raison = "" if nom == "N" and axial else raison
        ou = " et ".join(m(x) + " m" for x in sorted({x for x in lieux if x is not None}))
        if lieux and (raison or ou):
            out.append(f"{nom} = 0" + (f", {raison}" if raison else f" à x = {ou}"))
    return " ; ".join(out) + "." if out else ""


def limites(R, fl: Optional[Dict] = None) -> Tuple[List[Limite], str]:
    """(les lignes du tableau « Efforts et flèche » : une ``Limite`` par ligne de calcul, sous le nom et la formule de sa grandeur ; la phrase
    qui dit d'où viennent les valeurs, et les efforts nuls)."""
    es, _ecrits, st = efforts(R, fl)
    return ([Limite(e.titre + (" : " + e.formule if e.formule else ""), n, s) for e in es for n, s in e.lignes],
            " ".join(t for t in (next((t for k, t in LEGENDES if st and k == st.b["modele"]), ""),
                                 LEGENDE_FLECHE if any("x′" in e.formule for e in es) else "", nuls(R, st) if st else "") if t))
