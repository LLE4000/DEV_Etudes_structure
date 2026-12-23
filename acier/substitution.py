# -*- coding: utf-8 -*-
"""Le moteur des SUBSTITUTIONS du module acier — une source pour les écrans et pour les notes de calcul.

Une substitution (``Sub``) : *grandeur = formule = valeurs remplacées = résultat unité*. Les nombres sont ceux du
moteur ; la formule est un gabarit Python (``template``) dont les identifiants sont remplacés par le symbole (forme
littérale, ``litteral``) ou par la valeur imprimée (forme numérique, ``numerique``). C'est ce qui rend chaque
substitution TESTABLE : ``verifier(sub)`` évalue le gabarit avec les nombres tels qu'ils sont imprimés et doit
retrouver le résultat du moteur (à l'arrondi d'affichage près) — la leçon de l'audit béton du 21/09/2026.

Ce fichier était le « kit » des doubles cornières (``acier/assemblages/poutre_poutre/doubles_cornieres/formules.py``,
qui garde ces noms lisibles) ; les écrans des cornières, des soudures, du garde-corps, du joint par éclisses, des
fondations de grues et la note A3 de tout le module acier (``acier/note_a3``) s'en servent : il n'appartient à aucun
d'eux (gabarit des notes acier, décision du 12/12/2026). Rien n'y est recalculé pour l'affichage : le résultat de
chaque substitution est une grandeur nommée par le moteur qui l'écrit."""
import math
import re
from dataclasses import dataclass, field

from acier import ecriture as EC
from acier.formats import F, pct

INF = 1e8


@dataclass
class Sub:
    """Une substitution : ``nom = template(symboles) = template(valeurs) =
    résultat unité``. ``vals`` : identifiant → (symbole, valeur) ou (symbole, valeur, décimales) — sans décimales
    données, la valeur s'imprime à quatre chiffres significatifs (``decimales``)."""
    nom: str
    template: str
    vals: dict = field(default_factory=dict)
    res: float = 0.0
    unit: str = ""
    nd: int = None          # décimales du résultat, au moins (None : automatique ; -1 : pourcentage) — ``imprime``


# --- formatage ----------------------------------------------------------
def decimales(v):
    """Décimales d'affichage : entier → 0 ; sinon quatre chiffres significatifs, quatre décimales au plus — davantage quand
    elles laisseraient moins de trois chiffres utiles à une petite valeur (0,00686 : « 0,00686 », jamais « 0,0069 » ;
    I_T/I_p = 0,00905 contre 0,00896, jamais « 0,009 » contre « 0,009 » : lot DH, étape 5, S3 point 7,
    ``acier.ecriture.decimales_utiles``)."""
    if v is None or not math.isfinite(v):
        return 0
    if abs(v - round(v)) < 1e-9:
        return 0
    if v == 0:
        return 0
    nd = max(0, min(4, 3 - int(math.floor(math.log10(abs(v))))))
    return EC.decimales_utiles(v, nd) if nd == 4 else nd


def fmt(v, nd=None):
    """Un nombre tel qu'il est imprimé : la virgule, sans zéros inutiles, les milliers à l'espace fine insécable comme dans
    les tableaux (« 1 004 » ; lot DH, étape 5, S3 point 10)."""
    if v is None or not math.isfinite(v):
        return "—"
    nd = decimales(v) if nd is None else nd
    s = F(v, nd)
    if "," in s:
        s = s.rstrip("0").rstrip(",")
    return EC.milliers(s).replace("-", "−")


def imprime(v, nd):
    """Un RÉSULTAT à ``nd`` décimales au moins, tel que ``resultat`` l'imprime, et à trois chiffres utiles au moins (lot DH,
    étape 5, S3 point 7) : la flèche d'une console, 0,00686 mm à trois décimales, s'imprimait « 0,007 mm » ; M_h = 0,050625
    kN·m, « 0,051 » sur sa ligne et « 0,0506 » dans σ = M_h/W, la ligne suivante — la ligne qui REPREND un résultat le porte à
    quatre chiffres (``terme``) : la sienne en garde trois (``acier.ecriture.decimales_utiles``)."""
    return fmt(v, nd if nd is None or nd < 0 or v is None else EC.decimales_utiles(v, nd))


def terme(v):
    """Un terme tel qu'il est imprimé : ``v`` = (symbole, valeur) ou (symbole, valeur, décimales)."""
    return fmt(v[1], v[2] if len(v) > 2 else None)


def nombre(s):
    """La valeur d'un nombre imprimé."""
    return float(s.replace("−", "-").replace(EC.FINE, "").replace(",", "."))


_IDENT = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_(])")
_FONCTIONS = {"sqrt", "min", "max", "abs", "pi"}


# le jeton d'un facteur 1000 (unités), posé avant la substitution des identifiants : deux séparateurs invisibles, AUCUN
# caractère d'identifiant — avec une lettre (« k »), un terme nommé k prenait sa place et le « × 10³ » s'imprimait
# « × 100 » (trouvé le 11/11/2026 dans les fondations de grues : la part de V, en %)
_KILO = "\u2063\u2063"
_PI = re.compile(r"(?<!\w)pi(?!\w)")                 # la constante seule : « H_pied » ne devient pas « H_πed »
_MOINS_UNAIRE = re.compile(r"(^|[(,]\s*)-(?=\S)")    # un moins en tête, après « ( » ou « , » : le vrai signe moins
_CONSTANTE = re.compile(r"(?<![\w.,])\d{4,}(?![\w.])")   # une constante du gabarit (« 22000*((fck + 8)/10)**0.3 »)


def _habiller(expr, numerique):
    """Opérateurs et constantes en typographie : ** → exposant (², ³, ⁴, ^1,5 ; tout autre exposant « ^ » :
    « d^α », « (d/c1)^0,2 », que l'évaluateur des notes relit), sqrt → √, abs → | |, * → · (littéral) ou ×
    (numérique), point décimal → virgule, facteurs d'unités → 10³ / 10⁶, milliers d'une constante à l'espace fine."""
    expr = expr.replace("**1.5", "^1,5").replace("**2", "²").replace("**3", "³").replace("**4", "⁴")
    expr = expr.replace("**", "^")
    expr = re.sub(r"sqrt\(3\)", "√3", expr)
    expr = expr.replace("sqrt(", "√(")
    expr = re.sub(r"abs\(([^()]*)\)", r"|\1|", expr)
    expr = _PI.sub("π", expr)
    expr = re.sub(r"(?<![A-Za-z])(\d+)\.(\d+)", r"\1,\2", expr)
    expr = expr.replace("1e6", "10⁶").replace(_KILO, "10³")
    expr = _CONSTANTE.sub(lambda m: EC.milliers(m.group(0)), expr)
    expr = expr.replace("*", " × " if numerique else "·")
    expr = expr.replace(" - ", " − ")
    expr = _MOINS_UNAIRE.sub(lambda m: m.group(1) + "−", expr)
    return expr


def _sans_unites(t):
    return re.sub(r"(\*|/)1(?:000|e6)(?![0-9.])", "", t)


def litteral(s):
    """La forme littérale (symboles), sans les facteurs d'unités."""
    def rep(m):
        ident = m.group(1)
        if ident in _FONCTIONS:
            return ident
        return s.vals[ident][0] if ident in s.vals else ident
    return _habiller(_IDENT.sub(rep, _sans_unites(s.template)), False)


# ------------------------------------------------------------------ la règle des puissances négatives (UNE écriture)
# Un terme NÉGATIF élevé à une puissance s'écrit entre parenthèses : « (−244,2)² » — « −244,2² » se lit −(244,2²)
# (NA3 4/7 : la contrainte de l'âme d'un joint par éclisses dont la section nette n'existe pas ; les soudures depuis
# l'audit du 28/11/2026, SDR-12 : « √(0² + −157,9² + 747,9²) »). UNE écriture de la règle, ``parentheses`` : la forme
# numérique de chaque substitution (``numerique``) et les chaînes écrites à la main la suivent (constat 12 de la
# relecture NA3, fondu au lot NA4 4/7 : la copie des soudures, ``acier/soudures/formules.parentheses``, a disparu ;
# tests/test_note_a3_relecture.py § 12 en casse une version exprès). Le terme : le signe moins typographique, ses
# chiffres (les milliers séparés par une espace fine ou insécable, l'écriture des écrans), sa virgule ; la puissance :
# ², ³, ⁴ ou « ^ » (``_habiller``). Un « − » collé à un mot, à une virgule ou à une parenthèse fermante n'est pas le
# signe d'un terme. Un moins qui porte sur la PUISSANCE s'écrit devant sa parenthèse : « −(x²) », jamais « −x² ».
_PUISSANCE_NEGATIVE = re.compile(r"(?<![\w,)])(−\d[\d\u202f\u00a0]*(?:,\d+)?)(?=[²³⁴^])")


def parentheses(texte):
    """« √(0² + −157,9² + 747,9²) » → « √(0² + (−157,9)² + 747,9²) » : le carré porte sur le nombre négatif, comme le
    moteur le calcule ; seule l'écriture change (voir l'en-tête de la règle)."""
    return _PUISSANCE_NEGATIVE.sub(r"(\1)", texte)


def numerique(s):
    """La forme numérique (valeurs imprimées), un terme négatif élevé à une puissance entre parenthèses
    (``parentheses``)."""
    t = re.sub(r"(?<=[*/])1000(?![0-9.])", _KILO, s.template)

    def rep(m):
        ident = m.group(1)
        if ident in _FONCTIONS:
            return ident
        if ident not in s.vals:
            return ident
        return terme(s.vals[ident])
    return parentheses(_habiller(_IDENT.sub(rep, t), True))


def resultat(s):
    if s.nd == -1:
        return pct(s.res, 1)
    return imprime(s.res, s.nd) + (" " + s.unit if s.unit else "")


def morceaux(s):
    """``(morceaux, résultat)`` : les membres « nom », « littéral », « numérique » (sans doublon)
    et le résultat avec son unité — ``rendre`` les joint par « = », la note compose chacun."""
    if not s.template:
        return [s.nom], resultat(s)
    lit = litteral(s)
    num = numerique(s)
    parts = [s.nom]
    if lit != s.nom:
        parts.append(lit)
    if num != lit and num != imprime(s.res, s.nd):
        parts.append(num)
    return parts, resultat(s)


def rendre(s):
    """« Fv,Rd = αv·fub·A/γM2 = 0,6 × 800 × 245 / 1,25 = 94,08 kN »."""
    parts, res = morceaux(s)
    return " = ".join(parts + [res])


def evaluer(s):
    """Évalue le gabarit avec les nombres tels qu'ils sont imprimés."""
    env = {k: nombre(terme(v)) for k, v in s.vals.items()}
    env.update(sqrt=math.sqrt, min=min, max=max, abs=abs, pi=math.pi)
    return eval(s.template, {"__builtins__": {}}, env)  # noqa: S307 — gabarits internes


def verifier(s, tol=0.012):
    """``(ok, valeur évaluée)`` : la substitution imprimée redonne-t-elle le
    résultat du moteur ? Tolérance relative : l'arrondi d'affichage."""
    if not s.template or s.res is None or not math.isfinite(s.res) or abs(s.res) > INF:
        return True, s.res
    v = evaluer(s)
    ref = s.res
    if abs(ref) < 1e-9:
        return abs(v) < 1e-6, v
    return abs(v - ref) / abs(ref) <= tol, v
