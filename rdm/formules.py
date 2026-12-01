# -*- coding: utf-8 -*-
"""Une FORMULE ÉCRITE comme à l'écran (« P·a·b/L », « 5·q·L⁴/(384·E·I) », « P·c·(L² − c²)^1,5/(9·√3·E·I·L) »), lue et
évaluée par le moteur — bibliothèque standard seule.

Pourquoi : une fiche du formulaire (rdm/formulaire_poutres.py) écrit ses formules UNE fois ; le moteur évalue CE texte-là
pour l'exemple numérique, et les tests comparent sa valeur à la résolution générale (rdm/poutres.resoudre). La formule
affichée est donc celle qui calcule : il n'existe pas de seconde copie, en Python, qui pourrait diverger d'elle.

La notation (celle des feuilles de calcul du site) :
  - nombres à virgule ou à point (« 1,5 », « 0.5 ») ; identifiants d'une lettre latine ou grecque, avec un indice après
    un tiret bas (« R_A », « M_max », « ω_B,1 ») ; « E·I » est UN identifiant (la rigidité de flexion, en kN·m²) ;
  - opérateurs « + », « − » (ou « - »), « · » (ou « × », « * »), « / », « ^ » (puissance), exposants « ² ³ ⁴ ⁵ » ;
  - « √ » devant un nombre, un identifiant ou une parenthèse ; parenthèses ( ), [ ] et { } ;
  - « min(u ; v) » et « max(u ; v) » (le point-virgule sépare, la virgule est décimale) ; « π ».

Aucune évaluation de texte Python (pas d'``eval``) : une descente récursive sur ces seuls jetons. Une formule mal
écrite, ou une variable absente, lève ``ErreurFormule`` avec la raison.
"""
import math
import re
from typing import Dict, List, Tuple

EXPOSANTS = {"²": 2, "³": 3, "⁴": 4, "⁵": 5, "⁶": 6}
FONCTIONS = {"min": min, "max": max}
_JETON = re.compile(r"\s*(?:(?P<nombre>\d+(?:[.,]\d+)?)|(?P<fonction>min|max)(?=\s*\()"
                    r"|(?P<ident>E·I|[A-Za-zα-ωΑ-Ω](?:_[A-Za-z0-9α-ω]+(?:,[A-Za-z0-9]+)*)?)"
                    r"|(?P<expo>[²³⁴⁵⁶]+)|(?P<op>[-+−·×*/^()\[\]{}√;]))")
OUVRANTES = {"(": ")", "[": "]", "{": "}"}


class ErreurFormule(ValueError):
    """Une formule illisible, ou une variable qui manque : le message dit laquelle."""


def jetons(texte: str) -> List[Tuple[str, str]]:
    """Les jetons d'une formule : [(sorte, texte)], sorte ∈ nombre, ident, expo, op."""
    out, pos, s = [], 0, str(texte)
    while pos < len(s):
        if s[pos:].strip() == "":
            break
        m = _JETON.match(s, pos)
        if not m or m.end() == pos:
            raise ErreurFormule(f"formule illisible à « {s[pos:pos + 12]} » : {s}")
        sorte = m.lastgroup
        out.append((sorte, m.group(sorte)))
        pos = m.end()
    return out


def identifiants(texte: str) -> List[str]:
    """Les identifiants d'une formule, dans l'ordre, sans doublon."""
    vus: List[str] = []
    for sorte, t in jetons(texte):
        if sorte == "ident" and t not in vus:
            vus.append(t)
    return vus


class _Lecteur:
    def __init__(self, texte: str, valeurs: Dict[str, float]):
        self.j = jetons(texte)
        self.k = 0
        self.v = valeurs
        self.texte = texte

    def voir(self):
        return self.j[self.k] if self.k < len(self.j) else (None, None)

    def prendre(self):
        t = self.voir()
        self.k += 1
        return t

    def somme(self) -> float:
        x = self.produit()
        while self.voir()[1] in ("+", "−", "-"):
            op = self.prendre()[1]
            y = self.produit()
            x = x + y if op == "+" else x - y
        return x

    def produit(self) -> float:
        x = self.unaire()
        while self.voir()[1] in ("·", "×", "*", "/"):
            op = self.prendre()[1]
            y = self.unaire()
            if op == "/":
                if y == 0:
                    raise ErreurFormule(f"division par zéro : {self.texte}")
                x = x / y
            else:
                x = x * y
        return x

    def unaire(self) -> float:
        if self.voir()[1] in ("−", "-"):
            self.prendre()
            return -self.unaire()
        if self.voir()[1] == "+":
            self.prendre()
            return self.unaire()
        return self.puissance()

    def puissance(self) -> float:
        x = self.primaire()
        while True:
            sorte, t = self.voir()
            if sorte == "expo":
                self.prendre()
                for c in t:
                    x = x ** EXPOSANTS[c]
            elif t == "^":
                self.prendre()
                x = x ** self.unaire_puissance()
            else:
                return x

    def unaire_puissance(self) -> float:
        if self.voir()[1] in ("−", "-"):
            self.prendre()
            return -self.primaire()
        return self.primaire()

    def primaire(self) -> float:
        sorte, t = self.prendre()
        if sorte == "nombre":
            return float(t.replace(",", "."))
        if sorte == "fonction":
            if self.prendre()[1] != "(":
                raise ErreurFormule(f"« {t} » attend une parenthèse : {self.texte}")
            args = [self.somme()]
            while self.voir()[1] == ";":
                self.prendre()
                args.append(self.somme())
            if self.prendre()[1] != ")":
                raise ErreurFormule(f"parenthèse non fermée après « {t} » : {self.texte}")
            return float(FONCTIONS[t](args))
        if sorte == "ident":
            if t not in self.v:
                if t == "π":
                    return math.pi
                raise ErreurFormule(f"variable « {t} » absente : {self.texte}")
            return float(self.v[t])
        if t == "√":
            x = self.primaire()
            if x < 0:
                raise ErreurFormule(f"racine d'un nombre négatif : {self.texte}")
            return math.sqrt(x)
        if t in OUVRANTES:
            x = self.somme()
            if self.prendre()[1] != OUVRANTES[t]:
                raise ErreurFormule(f"parenthèse non fermée : {self.texte}")
            return x
        raise ErreurFormule(f"jeton inattendu « {t} » : {self.texte}")


def evaluer(texte: str, valeurs: Dict[str, float]) -> float:
    """La valeur de la formule pour ces variables (unités cohérentes : celles de l'appelant)."""
    lu = _Lecteur(texte, valeurs)
    x = lu.somme()
    if lu.k != len(lu.j):
        raise ErreurFormule(f"fin de formule inattendue à « {lu.voir()[1]} » : {texte}")
    if not math.isfinite(x):
        raise ErreurFormule(f"valeur non finie : {texte}")
    return x
