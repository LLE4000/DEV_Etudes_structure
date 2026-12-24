# -*- coding: utf-8 -*-
"""Le gabarit des notes acier — la note SANS les taux (une responsabilité : ce qui s'écrit à la place d'un taux).

Demande du propriétaire (25/11/2026) : « afficher les pourcentages de résultats dans la note de calcul ou pas. […] Si
je dimensionne tout, je n'ai pas envie qu'on voie en un clin d'œil que j'ai dimensionné tout à 60 % » —
``infos["sans_taux"]`` (``SANS_TAUX``), recopié dans ``doc_meta``. La note garde alors tout ce qui PROUVE — Ed, Rd, le
verdict de chaque vérification (``verdict`` : « OK » / « NON OK »), la vérification dimensionnante — et n'écrit plus un
seul pourcentage (décision du 10/12/2026 : pas même un seuil, « HEd > 0,1·VEd » — ``masquer``).

Ces règles servent les notes A4 des assemblages (``acier/assemblages/note_kit.py`` les rend lisibles sous leurs noms)
et toutes les notes A3 du module acier."""
import re

from acier.substitution import fmt

SANS_TAUX = "sans_taux"                     # la clé de ``infos`` (l'écran du site) et de ``doc_meta`` (les notes)


def sans_taux(doc):
    """La note s'écrit-elle SANS les taux ? (``doc`` : le ``doc_meta`` d'une note, ou les ``infos`` qu'elle reçoit.)"""
    return bool((doc or {}).get(SANS_TAUX))


HORS_VERDICT = "hors verdict"   # une vérification EN INFORMATION (le moteur la nomme hors verdict) : ni OK ni NON OK


def verdict(ok, en_verdict=True, mot=""):
    """Ce que la colonne η d'un tableau dit à la place d'un taux ; « hors verdict » pour une vérification que le moteur
    donne en information (``en_verdict`` faux : le maximum du congé d'une cornière en méthode historique) — ou ``mot``,
    le mot de l'écran qui dit pourquoi (« bloqué », « non couvert », « hors domaine »)."""
    if not en_verdict:
        return mot or HORS_VERDICT
    return "OK" if ok else "NON OK"


# « η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 % » : la ligne qui finit une vérification, dans les six moteurs
_ETA_COMPAREE = re.compile(r"η = (?P<ed>[^=;]+?) / (?P<rd>[^=;]+?) = (?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%\s*(?P<op>≤|>)\s*100\s*%")
# « … = 27,0 % », « → 85 % », « (85 %) » : un taux en fin d'égalité ou entre parenthèses (les lignes substituées des doubles
# cornières, les tableaux « calcul à la main » du pied de poteau)
_TAUX_FINAL = re.compile(r"\s*(?:=|→)\s*(?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%|\s*\((?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%\)")


# « béton d'ancrage à 107,7 %, hors périmètre » : un taux dit dans une phrase (le motif « à vérifier » du pied de poteau)
_TAUX_DIT = re.compile(r"\s+à\s+(?:>\s*)?[-−]?\d+(?:[.,]\d+)?\s*%")
# « une seule file sous NEd : 115,7 % avec le plafond du §3.6.1(10) » : un taux qui dépasse, donné par une raison du statut
# (acier/assemblages/une_rangee.py) ; sans les taux, le mot du dépassement
_TAUX_AVEC = re.compile(r" : (?:>\s*)?\d+(?:,\d+)?\s*% avec ")
# un seuil écrit en pourcentage d'une grandeur (« 10 % de VEd ») : sans les taux, il s'écrit en fraction (« 0,1·VEd »)
_SEUIL = re.compile(r"(\d+(?:,\d+)?)\s*%\s+de\s+")
# le seuil du taux lui-même (« au-delà de 100 % », l'avis du béton d'ancrage du pied de poteau) : sans les taux, la
# résistance
_SEUIL_100 = re.compile(r"(au-delà|au-dessus) de 100\s*%")


def masquer_taux(texte):
    """Un texte de la note SANS ses taux : « η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 % » devient « 66,70 kN ≤ 83,07 kN »
    (la comparaison reste, le pourcentage part) ; ailleurs, le « = 27,0 % », le « → 85 % », le « (85 %) » ou le
    « à 107,7 % » est retiré, et « : 115,7 % avec … » s'écrit « : résistance dépassée avec … ». Un SEUIL (« au-delà de
    100 % ») n'est pas un taux : il reste."""
    t = _ETA_COMPAREE.sub(lambda m: m.group("ed").strip() + " " + m.group("op") + " " + m.group("rd").strip(), texte)
    return _TAUX_DIT.sub("", _TAUX_FINAL.sub("", _TAUX_AVEC.sub(" : résistance dépassée avec ", t)))


def masquer(texte, sans):
    """Un texte libre d'une note A3 SANS les taux : ses pourcentages retirés (``masquer_taux``) et un seuil en
    pourcentage d'une grandeur écrit en fraction (« HEd > 10 % de VEd » → « HEd > 0,1·VEd »), le seuil du taux en mots
    (« au-delà de 100 % » → « au-delà de la résistance ») — la note sans les taux n'écrit plus un seul « % » (décision
    du 10/12/2026). Avec les taux (``sans`` faux) : le texte tel quel."""
    if not sans:
        return texte
    t = _SEUIL_100.sub(lambda m: m.group(1) + " de la résistance", masquer_taux(texte))
    return _SEUIL.sub(lambda m: fmt(float(m.group(1).replace(",", ".")) / 100) + "·", t)


# ------------------------------------------------------------------ une INTERACTION sans les taux (lot DH, étape 3, K2.5)
# Décision du bureau du 16/12/2026 (la réponse 3 du propriétaire, « Somme sans sa valeur ») : « efforts et résistances
# écrits, sans calculer le rapport : 12,3/(1,4 × 45,2) + 8,1/37,6 ≤ 1 : OK. La preuve se refait à la main ; le taux ne se
# lit plus d'un coup d'œil. » Ce qui s'écrit À LA PLACE d'un rapport (le client le marque : ``developpement``,
# ``SubRapport``, ``SubReprise``, ``SubSomme``, ``Interaction``) :
# - la somme d'une interaction : sa relation à sa limite, celle du MOTEUR (``relation`` : « ≤ 1 », « > 1 ») ;
# - sa dernière ligne : « Σ ≤ 1 : OK » (``fin_interaction`` : le mot est celui du verdict du chapitre, ``verdict``) ;
# - un rapport repris par une autre formule : son QUOTIENT, à la place de sa valeur (``en_quotient``) ;
# - la ligne d'un rapport : sa formule et sa substitution, sans sa valeur (la composition : ``composer``).


def relation(tient):
    """« ≤ » ou « > » : la comparaison du MOTEUR (Ed ≤ Rd), jamais une réévaluation de la substitution imprimée."""
    return "≤" if tient else ">"


def comparaison(inter):
    """« ≤ 1 » : ce que la somme d'une interaction écrit à la place de sa valeur (sa troisième colonne)."""
    return f"{relation(inter.tient)} {inter.limite}"


def fin_interaction(inter, mot):
    """« Σ ≤ 1 : OK », « η2 + 0,8·η1 ≤ 1,4 : OK », « Σ > 1 : bloqué » : la dernière ligne d'une interaction sans les
    taux — ``mot`` : le verdict du chapitre (``verdict``)."""
    return f"{inter.somme} {comparaison(inter)} : {mot}"


_IDENT = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_(])")   # (``acier.substitution``)
_FONCTIONS = {"sqrt", "min", "max", "abs", "pi"}


def _au_niveau(expr):
    """La sorte d'une expression (un gabarit) à son niveau le plus haut : « + » (une somme ou une différence), « * »
    (un produit ou un quotient), « » (un terme seul, une fonction appelée, une parenthèse)."""
    prof, sorte, prec = 0, "", ""
    for k, c in enumerate(expr):
        if c in "([":
            prof += 1
        elif c in ")]":
            prof -= 1
        elif prof == 0 and c in "+-" and (prec.isalnum() or prec in "_.)") and not _EXPOSANT.search(expr[:k]):
            return "+"                                   # (un « - » après un opérateur ou « ( » est un signe, pas une
        elif prof == 0 and c in "*/":                    #  différence ; « 1e-5 » : un exposant)
            sorte = "*"
        if not c.isspace():
            prec = c
    return sorte


_EXPOSANT = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?e$")


def _voisins(t, i, j):
    """Ce qui entoure ``t[i:j]`` dans un gabarit : (l'opérateur à sa gauche, celui à sa droite) — « » au bord, « ( »,
    « , », « + », « - », « * », « / », « ** »."""
    g = t[:i].rstrip()
    d = t[j:].lstrip()
    gauche = "**" if g.endswith("**") else (g[-1:] if g else "")
    droite = "**" if d.startswith("**") else (d[:1] if d else "")
    return gauche, droite


def _parentheses(sorte, gauche, droite):
    """Un quotient inséré à la place d'un terme : faut-il ses parenthèses ? (la priorité des opérations du gabarit)"""
    if droite == "**" or gauche == "**":
        return sorte != ""
    if sorte == "+":
        return not (gauche in ("", "(", ",", "+") and droite in ("", ")", ",", "+", "-"))
    if sorte == "*":
        return gauche == "/"
    return False


def en_quotient(s, rapports):
    """La ligne ``s`` (une ``Sub``) avec chaque rapport qu'elle reprend écrit en QUOTIENT à la place de sa valeur —
    ``rapports`` : {identifiant du gabarit de ``s`` : la ``Sub`` du rapport (sa formule est son quotient : « N/Npl »)}.
    La forme littérale reste celle de ``s`` (« Mpl,y,Rd·(1 − n)/(1 − 0,5·a) ») ; la forme numérique écrit les termes du
    rapport (« 151 × (1 − 400/1835)/(1 − 0,5 × 0,2316) ») — entre parenthèses seulement là où la priorité des
    opérations l'exige (« (400/1835)^1,7 », « 0,8 × (… + …) ») ; le résultat est celui de ``s``, la valeur que le moteur a
    calculée : l'évaluateur des tests évalue la substitution écrite (une ``SubLit``)."""
    from acier.note_a3 import developpement as D
    t, vals = s.template, dict(s.vals)
    for n, (ident, r) in enumerate(sorted(rapports.items())):
        prefixe = f"q{n}_"

        def renomme(m, r=r, prefixe=prefixe):
            x = m.group(1)
            return prefixe + x if x in r.vals else x
        expr = _IDENT.sub(renomme, r.template)
        sorte = _au_niveau(r.template)
        morceaux, k = [], 0
        for m in _IDENT.finditer(t):
            if m.group(1) != ident:
                continue
            g, d = _voisins(t, m.start(), m.end())
            morceaux.append(t[k:m.start()] + (f"({expr})" if _parentheses(sorte, g, d) else expr))
            k = m.end()
        t = "".join(morceaux) + t[k:]
        vals.pop(ident, None)
        vals.update({prefixe + x: v for x, v in r.vals.items()})
    return D.SubLit(s.nom, t, vals, s.res, s.unit, s.nd, lit=getattr(s, "lit", "") or D._litteral(s))
