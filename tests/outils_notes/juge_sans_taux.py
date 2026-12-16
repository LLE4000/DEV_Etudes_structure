# -*- coding: utf-8 -*-
"""Le JUGE du texte hors de propos (lot DH, G1) — écrit UNE fois, indépendant des textes qu'il juge : il lit les lignes
du PDF rendu (``lecture_pdf.lignes``), comme l'œil.

DANS UNE NOTE SANS LES TAUX (une note A3 rendue avec ``sans_taux``) :
- ni « % », ni le mot « taux », ni « attention », ni « dès » suivi d'un nombre, ni « à l'entier » ;
- PAR VALEUR : aucun nombre décimal égal, à ``TOLERANCE`` près (0,001), à un taux η de la MÊME note rendue avec les
  taux (chaque « x % » qu'elle imprime, lu x/100) — c'est la seule garde qui voit « Σ = 0,74 » ou « max(0,5637 ;
  0,3579) » ; un nombre d'un seul chiffre après la virgule (« 0,5 ») n'est pas lu, ni un taux nul (une coïncidence
  avec un taux rond serait trop probable : « 0,00 » d'une coordonnée), ni ce qui n'est pas un taux par sa FORME
  (``facteur`` : un facteur « 355/1,00 », une quantité « 3,00 m », la constante d'une formule « p1/(3·d0) − 0,25 ») ;
DANS TOUTES LES NOTES :
- aucun « de le » ni « à le » devant un nom (devant un infinitif, « de le calculer », c'est du français) ;
- aucun REPÈRE INTERNE (décision Q3 a du chef de lot : on retire les identifiants, pas le sens) : « P-<chiffres> »,
  « tranché par le bureau le », « module » suivi d'un nom propre de module, « l'outil », « l'application », un
  chemin de fichier « x/y.py », une cellule de classeur (« classeur C19 »)."""
import re

TOLERANCE = 0.001
PLANCHER = 0.005              # un taux nul (« 0,0 % ») ne se lit pas par valeur : « 0,00 » est partout (une coordonnée…)
_POURCENT = re.compile(r"(?<![\d,])(\d{1,4}(?:,\d+)?)\s?%")
_DECIMAL = re.compile(r"(?<![\d,.\w])(\d{1,3},\d{2,})(?![\d,]|\s?%)")
_MOTS_SANS = [
    ("« % » dans une note sans les taux", re.compile(r"%")),
    ("le mot « taux » dans une note sans les taux", re.compile(r"\btaux\b", re.I)),
    ("« attention » dans une note sans les taux", re.compile(r"\battention\b", re.I)),
    ("« dès » suivi d'un nombre dans une note sans les taux", re.compile(r"\bdès\s+\d")),
    ("« à l'entier » dans une note sans les taux", re.compile(r"\bà l['’]entier\b")),
]
_DE_LE = re.compile(r"(?<![\w’'])(de|à) le\s+([^\s,;:.]+)", re.I)
_INFINITIF = re.compile(r"(?:er|ir|re|oir)$")
_REPERES = [
    ("repère interne « P-n »", re.compile(r"(?<![\w-])P-\d+\b")),
    ("repère interne « tranché par le bureau le »", re.compile(r"tranché par le bureau le\b", re.I)),
    ("repère interne « module » + nom de module", re.compile(r"\bmodules?\s+(?:[«\"]\s*)?[A-ZÉÈÀ][\w’'-]")),
    ("repère interne « l'outil »", re.compile(r"\bl['’]outil\b", re.I)),
    ("repère interne « l'application »", re.compile(r"\bl['’]application\b", re.I)),
    ("repère interne : chemin de fichier", re.compile(r"(?<![\w/])[\w-]+(?:/[\w-]+)+\.py\b")),
    ("repère interne : cellule de classeur", re.compile(r"\bclasseur(?:\s+[A-Z]{1,3}\d{1,5})+\b")),
]


_FOIS = "×·/*÷"
_GROUPE_FACTEUR = re.compile(r"(?:[×·/*÷]|√)\s*\(\s*[−-]?\s*$")   # « 1/(0,8079 + … », « × (−0,7071) », « √(0,8079² »
_OPERATEUR = re.compile(r"\s*[−+-]\s*$")


def _terme_precedent(avant):
    """Le terme qui précède « ± » à la fin de ``avant`` (parenthèses comprises : « 118,5/(3 × 22) »)."""
    m = _OPERATEUR.search(avant)
    if not m:
        return None
    k, prof = m.start() - 1, 0
    while k >= 0:
        ch = avant[k]
        if ch == ")":
            prof += 1
        elif ch == "(":
            if prof == 0:
                break
            prof -= 1
        elif prof == 0 and ch in ";=:":
            break
        k -= 1
    return avant[k + 1:m.start()]


def facteur(t, i, j):
    """Le nombre ``t[i:j]`` n'est-il PAS un taux par sa FORME ? Un taux écrit en décimal est un résultat ou un terme
    (« Σ = 0,74 », « max(0,5637 ; 0,3579) », « 0,47 + 0,30 ») : sans dimension, jamais multiplié ni divisé. Ne le sont
    donc pas, quelle que soit leur valeur :
    - un FACTEUR (multiplié ou divisé : « 355/1,00 », « 0,25·Σleff », « 2,5 × 0,5833 × 470 »), y compris en tête d'un
      groupe multiplié, divisé ou sous un radical (« 1/(0,8079 + … », « × (−0,7071) », « √(0,8079² ») ;
    - une QUANTITÉ, suivie de son unité (« 3,00 m », « 2,31 mm » : un mot qui n'est pas un mot-outil) ;
    - la CONSTANTE d'une formule, ajoutée à un quotient (« p1/(3·d0) − 0,25 »).
    Un nombre égal à un taux sous l'une de ces formes n'est qu'une coïncidence de valeur."""
    from outils_notes.juge_coupures import MOTS_OUTILS
    avant = t[:i].rstrip()
    apres = t[j:].lstrip()
    if (avant[-1:] in _FOIS and avant[-1:] != "") or (apres[:1] in _FOIS and apres[:1] != ""):
        return True
    if _GROUPE_FACTEUR.search(t[:i]):
        return True
    mot = apres.replace("\u00a0", " ").split(" ")[0] if apres else ""
    if mot[:1].isalpha() and mot.lower().strip(".,;:()") not in MOTS_OUTILS:
        return True
    terme = _terme_precedent(t[:i])
    return bool(terme and "/" in terme)


def _lignes(doc):
    """[(page, texte, masque)] : les lignes lues ; ``masque`` (celle d'un cartouche) : le registre n'écrit que son
    empreinte."""
    from outils_notes.registre import masque
    out = []
    for p in doc.lecture:
        for ln in p["lignes"]:
            car = any(p["etiquettes"][i]["zone"] == "cartouche" for i in ln[5])
            out.append((p["n"], ln[4], masque if car else None))
    return out


def taux_de(doc):
    """Les taux η qu'une note AVEC les taux imprime : chaque « x % », lu x/100."""
    out = set()
    for _n, t, _m in _lignes(doc):
        for m in _POURCENT.finditer(t):
            v = round(float(m.group(1).replace(",", ".")) / 100.0, 6)
            if v >= PLANCHER:
                out.add(v)
    return out


def fautes(doc, avec=None):
    """Les fautes d'un document : [(motif, texte, page, où)] ; ``avec`` : la même note AVEC les taux quand ``doc`` est la
    note sans les taux."""
    out = []
    lignes = _lignes(doc)
    sans = doc.meta.get("sans") is True
    etas = sorted(taux_de(avec)) if (sans and avec is not None) else []
    for n, t, msq in lignes:
        dit = msq(t) if msq else t                       # le texte tel que le registre l'écrit
        if sans:
            for motif, rx in _MOTS_SANS:
                if rx.search(t):
                    out.append((motif, dit, n, None))
            if etas:
                for m in _DECIMAL.finditer(t):
                    if facteur(t, m.start(), m.end()):
                        continue
                    x = float(m.group(1).replace(",", "."))
                    if x >= PLANCHER and any(abs(x - e) <= TOLERANCE for e in etas):
                        out.append(("taux écrit en décimal (égal à un taux de la note avec les taux)", dit, n, None))
                        break
        for m in _DE_LE.finditer(t):
            if not _INFINITIF.search(m.group(2).lower()):
                out.append(("« de le » / « à le » devant un nom", dit, n, None))
                break
        for motif, rx in _REPERES:
            if rx.search(t):
                out.append((motif, dit, n, None))
    return out


def correction(doc, motif):
    """La correction du plan (ou la question en attente) qui retirera la faute."""
    if motif.startswith("taux écrit en décimal"):
        return "en attente de Q2"
    if motif.startswith("repère interne"):
        return "K2.6"
    if motif.startswith("« de le »"):
        return "K2.4"
    return {"soudures": "K2.1", "assemblages": "K2.2"}.get(doc.meta["genre"], "hors plan")
