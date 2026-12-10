# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — la mise en page PARTAGÉE (prototype NA1, NON branchée au bouton
« Note PDF » du site : aucune note existante ne change).

Ce module ne connaît AUCUN assemblage. Il compose des pages depuis une description (``Page``) que l'ADAPTATEUR d'un
type construit à partir du résultat du moteur ``R`` et des textes déjà écrits et testés du type (``formules.textes``,
``synthese``, ``notation``, la note A4 pour le bandeau et la conclusion). Rien n'y est recalculé : les nombres arrivent
formatés par ``acier.formats`` ; ce module CHOISIT, RANGE et DESSINE.

La page (demande du propriétaire, 10/12/2026 : des notes « aussi claires » que celles du bureau, en A3 paysage, avec
la charte du site) :

- en tête, le BANDEAU des notes du site (« Bureau d'Études … », titre, puce d'état, taux par élément, alertes,
  identification) — celui de la note A4 du type, réemployé tel quel ;
- à gauche, une colonne sur FOND GRIS CLAIR : « 1 Limites », les dessins, les pinces (Tab. 3.3), les hypothèses ;
- à droite, deux colonnes ENCADRÉES pour le développement : les vérifications groupées par ÉLÉMENT PHYSIQUE, chacune
  un BLOC numéroté — titre en couleur, référence en petit, À DROITE du titre le taux puis OK / NON OK (sans les taux :
  OK / NON OK seulement) ; une ligne qui dit OÙ et QUOI ; les données ; les lignes de calcul en TROIS colonnes
  alignées (« symbole = formule » | « = valeurs remplacées » | « = résultat » en gras, aligné à droite) ; un petit
  tableau pour les cas à deux directions ; une dernière ligne nette (« η = Ed / Rd = … » ou, sans les taux,
  « sollicitant : … résistant : … ») ;
- un RÉCAPITULATIF en fin de développement, la conclusion de la note A4 au bas de la dernière colonne de la page 1.

AUCUNE vérification n'est retirée faute de place (le défaut de la note A4, dont la boucle retire des formules) : un
bloc qui ne tient plus passe à la colonne suivante, puis à une page de SUITE (même charte, trois colonnes encadrées).
Ce qui a été imprimé est relevé (``NoteA3.blocs_imprimes``) : le test le compare aux vérifications de ``R``.
"""
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

from reportlab.lib.pagesizes import A3, landscape

from ndc_pdf.kit import Frame, mix
from ndc_pdf.styles import Encre
from acier.formats import pct
from acier.assemblages.note_kit import masquer_taux, verdict

A3L = landscape(A3)
M = 22                       # la marge de la charte (celle du bandeau des notes A4 : ``plat_ame.note.M``)
BAS = 40                     # le bas du corps ; au-dessous, les deux lignes du pied
GAP = 14                     # entre deux colonnes
L_GAUCHE = 336               # la colonne grise
PAD = 9                      # le retrait du contenu dans un cadre
S_CORPS, LEAD = 7.8, 10.4    # les lignes de calcul
S_TITRE = 10.4               # le titre d'un bloc (et son verdict)
S_REF = 6.5                  # la référence, les notes
S_GROUPE = 8.2               # le titre d'un groupe (élément physique)
S_TAB, LEAD_TAB = 7.3, 9.6   # les petits tableaux
S_SECTION = 7.0              # les titres de section de la colonne grise (ÉLÉVATION…)
X_MILIEU = 0.47              # le début de la colonne « = valeurs remplacées », en fraction de la largeur
ESPACE_BLOC = 9              # entre deux blocs
BOLD = "Carlito-Bold"


# ====================================================================== la description d'une page
@dataclass
class Ligne:
    """Une ligne de calcul : ``gauche`` (« symbole = formule »), ``milieu`` (« = valeurs remplacées »), ``droite``
    (« = résultat », gras, aligné à droite). ``pleine`` : un texte sur toute la largeur (un critère « a ≥ 3 mm », une
    chaîne qui ne se découpe pas) ; ``note`` : un commentaire du moteur, en petit ; ``gras`` : la dernière ligne."""
    gauche: str
    milieu: str = ""
    droite: str = ""
    gras: bool = False
    pleine: bool = False
    note: bool = False


@dataclass
class Tableau:
    """Un petit tableau : ``entetes``, ``lignes`` (listes de chaînes) ; ``droite`` : les colonnes alignées à droite ;
    ``etat`` : par ligne, None ou le verdict (True / False) d'une dernière colonne « OK / NON OK »."""
    entetes: Sequence[str]
    lignes: Sequence[Sequence[str]]
    droite: Sequence[int] = ()
    largeurs: Optional[Sequence[float]] = None      # en fraction de la largeur (None : la première plus large)
    etat: Optional[Sequence[Optional[bool]]] = None


@dataclass
class Bloc:
    """Une vérification. ``eta`` / ``ok`` : ceux du moteur ; ``ed`` / ``rd`` : ses Ed et Rd formatés (récapitulatif)."""
    cle: str
    titre: str
    ref: str
    eta: Optional[float]
    ok: Optional[bool]
    ed: str = ""
    rd: str = ""
    ou: str = ""
    donnees: str = ""
    lignes: List[Union[Ligne, Tableau]] = field(default_factory=list)
    fin: Optional[Ligne] = None
    gouverne: bool = False
    numero: int = 0


@dataclass
class Groupe:
    """Les vérifications d'un élément physique (« Boulons », « Plat d'âme »…)."""
    titre: str
    blocs: List[Bloc]


@dataclass
class Page:
    """Ce que l'adaptateur d'un type donne à la mise en page."""
    titre: str                                           # pour l'en-tête d'une page de suite
    bandeau: Callable                                    # bandeau(d) → y : le bas du bandeau (note A4 du type)
    conclusion: Optional[Callable]                       # conclusion(d, x, w) → hauteur (au bas, x et w donnés)
    limites: Tableau
    dessins: Sequence[Tuple[str, object]]                # (titre, dessin peignable par ``peindre``)
    peindre: Callable                                    # peindre(d, dessin, x, y, w, h)
    pinces: Optional[Tableau]
    hypotheses: Sequence[str]
    groupes: Sequence[Groupe]
    sans_objet: Sequence[str]
    recap_fin: Sequence[Tuple[str, Optional[bool]]]      # lignes de fin du récapitulatif : (texte, verdict ou None)
    pied: Sequence[str]
    doc: dict = field(default_factory=dict)              # bureau, date, indice (l'en-tête d'une page de suite)


# ====================================================================== les trois colonnes
_OUVRANTES, _FERMANTES = "([{", ")]}"


def couper(texte, sep):
    """``texte`` coupé à chaque ``sep`` HORS parenthèses (« min(a ; b) » reste entier)."""
    out, prof, debut, i = [], 0, 0, 0
    while i < len(texte):
        ch = texte[i]
        if ch in _OUVRANTES:
            prof += 1
        elif ch in _FERMANTES:
            prof = max(0, prof - 1)
        elif prof == 0 and texte.startswith(sep, i):
            out.append(texte[debut:i])
            i += len(sep)
            debut = i
            continue
        i += 1
    out.append(texte[debut:])
    return out


_SYMBOLE = re.compile(r"^[^\s=<>≤≥:;]{1,18}$")
_UNITES = re.compile(r"(?<![A-Za-z])(?:kNm|kN|MPa|N/mm²|N/mm|mm²|mm³|mm⁴|mm|cm⁴|cm³|cm²|cm|N|m|rad)(?![A-Za-z])")
_RESULTAT = re.compile(r"^[−-]?\d[\d  .,]*(?:\s*(?:%|°|kNm|kN|MPa|N/mm²|N/mm|mm²|mm³|mm⁴|mm|cm⁴|cm³|cm²|cm|N|m|rad))?$")
_COMPARAISON = re.compile(r"[≤≥<>]")


def est_symbole(s):
    """Un symbole : un mot sans espace ni signe de relation (« Fv,Rd », « Av,net », « η », « ℓ »)."""
    return bool(_SYMBOLE.match(s.strip()))


def est_resultat(s):
    """Un résultat : un nombre, et son unité s'il en a une (« 94,08 kN », « 0,606 », « 43,7 % »)."""
    return bool(_RESULTAT.match(s.strip()))


def est_substitution(s):
    """Des valeurs remplacées : des nombres et des opérateurs, unités admises, aucune lettre (« 0,6 × 800 × 245/1,25 »,
    « 41,16 kN / 94,08 kN »)."""
    t = _UNITES.sub("", s)
    # (une lettre au sens d'Unicode : « × » n'en est pas une, « ℓ » et « γ » si)
    return bool(re.search(r"\d", t)) and not any(ch.isalpha() for ch in t) and not _COMPARAISON.search(t)


def trois_colonnes(chaine):
    """« A = B = C = D » → (« A = B », « = C », « = D ») : symbole et formule | valeurs remplacées | résultat.

    Les membres sont séparés par « = » entre espaces, hors parenthèses. Formes reconnues :

    - « S = résultat » → (« S », « », « = résultat ») ;
    - « S = formule » → (« S = formule », « », « ») ;
    - « S = formule = résultat » → (« S = formule », « », « = résultat ») ;
    - « S = valeurs = résultat » → (« S », « = valeurs », « = résultat ») ;
    - « S = formule = valeurs [= …] = résultat » → (« S = formule », « = valeurs [= …] », « = résultat »).

    None quand la chaîne ne se découpe pas PROPREMENT : le premier membre n'est pas un symbole (« Sans objet si … »,
    « VEd·z + |MEd| »), un membre est vide ou porte une relation (≤, ≥, <, >), le dernier membre d'une chaîne de trois
    membres ou plus n'est pas un résultat, ou un membre au-delà de la formule n'est pas une substitution. L'appelant
    imprime alors la chaîne TELLE QUELLE sur toute la largeur — elle n'est jamais réécrite."""
    m = [x.strip() for x in couper(chaine, " = ")]
    if len(m) < 2 or not est_symbole(m[0]) or any(not x for x in m) or any(_COMPARAISON.search(x) for x in m):
        return None
    if len(m) == 2:
        return (m[0], "", "= " + m[1]) if est_resultat(m[1]) else (m[0] + " = " + m[1], "", "")
    if not est_resultat(m[-1]):
        return None
    milieu = m[1:-1]
    if est_substitution(milieu[0]):
        if not all(est_substitution(x) for x in milieu):
            return None
        return m[0], "= " + " = ".join(milieu), "= " + m[-1]
    if len(milieu) == 1:
        return m[0] + " = " + milieu[0], "", "= " + m[-1]
    if not all(est_substitution(x) for x in milieu[1:]):
        return None
    return m[0] + " = " + milieu[0], "= " + " = ".join(milieu[1:]), "= " + m[-1]


# ---------------------------------------------------------------- le développement d'une vérification « en texte »
_SENS = {"ver": "vertical", "hor": "horizontal"}
_FIN_TAUX = re.compile(r"\s*(?:≤|>)\s*100\s*%\s*$")


def _apparait(sym, texte):
    """``sym`` figure-t-il dans ``texte`` comme symbole (pas dans un autre : « Fb,ver » n'est pas dans « Fb,ver,Rd ») ?"""
    i = texte.find(sym)
    while i >= 0:
        avant = texte[i - 1] if i else " "
        j = i + len(sym)
        apres = texte[j] if j < len(texte) else " "
        # (un exposant « qz² » ou un coefficient « 2ℓ » bordent un symbole ; une lettre, un chiffre ou une virgule non)
        if not avant.isalpha() and avant != "," and not (apres.isalpha() or apres.isdecimal() or apres in ",_"):
            return True
        i = texte.find(sym, i + 1)
    return False


def _est_definition(x):
    """« S = expression » avec un symbole à gauche."""
    g = couper(x, " = ")
    return len(g) > 1 and est_symbole(g[0])


def _definitions(formule):
    """Les morceaux de la formule générale : ``[(symbole ou None, expression, commentaires)]`` — « ; » sépare les
    formules, « avec » / « et » les définitions de leurs termes, « ≤ » deux définitions comparées (« Fw,Ed = … ≤ Fw,Rd
    = … »), « — » un commentaire du moteur. Un morceau sans symbole (un critère « a ≥ 3 mm », une phrase) garde
    ``None``."""
    out = []
    for seg in couper(formule or "", " ; "):
        seg = seg.strip()
        if not seg:
            continue
        morceaux = couper(seg, " — ")
        expr, notes = morceaux[0].strip(), [x.strip() for x in morceaux[1:] if x.strip()]
        # « … avec Fz = … et Fx = … » : coupé seulement si TOUT ce qui suit « avec » est fait de définitions (« Anv avec
        # (n1 − 1)·d0 si … » reste entier : c'est une phrase, pas une définition)
        parts = couper(expr, " avec ")
        termes = [x.strip() for p in parts[1:] for x in couper(p, " et ")]
        if not all(_est_definition(x) for x in termes):
            parts, termes = [expr], []
        cote = [x.strip() for x in couper(parts[0], " ≤ ")]
        principaux = cote if (len(cote) == 2 and all(_est_definition(x) for x in cote)) else [parts[0].strip()]
        # (l'ordre de lecture — un terme avant ce qui s'en sert — est rétabli par ``_ordonner``)
        for x in principaux + termes:
            g = couper(x, " = ")
            sym = g[0].strip() if len(g) > 1 and est_symbole(g[0]) else None
            out.append([sym, x, []])
        if out and notes:
            out[-1][2] += notes
    return out


def _valeurs(vals):
    """Les valeurs introduites : ``[(symbole, valeur)]`` pour chaque « S = nombre unité », et les autres morceaux tels
    quels (« catégorie A », « cas 1 = 701 kN », « hp = 290 ≥ 2,73·z = 136,5 mm »)."""
    nommees, textes = [], []
    for morceau in couper(vals or "", " ; "):
        for p in couper(morceau, " → "):
            p = p.strip().rstrip(".")
            if not p:
                continue
            g = couper(p, " = ")
            if len(g) == 2 and est_symbole(g[0]) and est_resultat(g[1]):
                nommees.append((g[0].strip(), g[1].strip()))
            else:
                textes.append(p)
    return nommees, textes


def _sens(sym):
    """(« αb », « ver ») pour « αb,ver » ; (« Fb,Rd », « hor ») pour « Fb,hor,Rd » ; None sans direction."""
    parts = sym.split(",")
    for i, p in enumerate(parts):
        if p in _SENS and i > 0:
            return ",".join(parts[:i] + parts[i + 1:]), p
    return None


def _ordonner(defs):
    """Les définitions dans l'ordre de LECTURE : chacune après celles dont elle se sert (ordre écrit sinon)."""
    syms = [d[0] for d in defs]
    vus, out = set(), []

    def visiter(i, pile):
        if i in vus or i in pile:
            return
        pile.add(i)
        sym, expr = defs[i][0], defs[i][1]
        rhs = expr.split(" = ", 1)[1] if (sym and " = " in expr) else expr
        for j, s in enumerate(syms):
            if j != i and s and s != "η" and _apparait(s, rhs):
                visiter(j, pile)
        pile.discard(i)
        vus.add(i)
        out.append(defs[i])

    for i in range(len(defs)):
        visiter(i, set())
    return out


def developper(textes, nom="", sans_taux=False):
    """Le développement d'une vérification dont le type écrit ses formules en TEXTE (``formules.textes`` : formule
    générale, valeurs introduites, ligne « η = Ed / Rd = … ») → ``(donnees, lignes, fin, non_decoupees)``.

    Rien n'est recalculé ni réécrit : chaque définition de la formule générale (« Fv,Rd = αv·fub·A/γM2 ») est APPARIÉE à
    la valeur que le moteur donne au même symbole (« Fv,Rd = 94,08 kN ») — la chaîne « Fv,Rd = αv·fub·A/γM2 = 94,08 kN »
    passe par ``trois_colonnes`` ; les valeurs d'un même symbole dans deux DIRECTIONS (« αb,ver », « αb,hor ») font un
    petit tableau ; les valeurs sans définition sont les DONNÉES du bloc ; la définition de « η » rejoint la dernière
    ligne. Une chaîne qui ne se découpe pas est imprimée telle quelle (``pleine``) et rendue dans ``non_decoupees``.

    Ce type n'écrit PAS les valeurs remplacées (« = 0,6 × 800 × 245/1,25 ») : sa colonne du milieu reste vide, sauf
    à la dernière ligne (« = 41,16 kN / 94,08 kN »). Un type qui les écrit (doubles cornières poutre–poutre : ``lignes``
    et ``morceaux``) remplit les trois colonnes par la même ``trois_colonnes``."""
    formule = textes[0] if textes else ""
    vals = textes[1] if len(textes) > 2 else ""
    eta = textes[-1] if len(textes) > 1 else ""
    if sans_taux:
        formule, vals = masquer_taux(formule), masquer_taux(vals)
    nommees, libres = _valeurs(vals)
    val = {}
    for s, v in nommees:
        val.setdefault(s, v)
    # les directions : un tableau « Sens | αb | k1 | Fb,Rd »
    sens = {}
    for s, v in nommees:
        x = _sens(s)
        if x:
            sens.setdefault(x[0], {})[x[1]] = v
    tableau = None
    if sens and all(len(d) == 2 for d in sens.values()):
        bases = list(sens)
        tableau = Tableau(["Sens"] + bases, [[_SENS[k]] + [sens[b][k] for b in bases] for k in ("ver", "hor")],
                          droite=tuple(range(1, len(bases) + 1)))
    else:
        sens = {}
    defs = _ordonner(_definitions(formule))
    employees = {s for s, _v in nommees if _sens(s) and sens}
    lignes, non_decoupees, eta_formule = [], [], None
    tableau_pose = False
    for sym, expr, notes in defs:
        if sym == "η":
            eta_formule = expr
            continue
        tc = None
        if sym and sym in val:
            tc = trois_colonnes(expr + " = " + val[sym])
            if tc:
                employees.add(sym)
            # (sinon — « qx = NEd/(2ℓ) ≤ fu/(√3·βw·γMu)·a » — la valeur n'est PAS collée au bout de la relation, où
            # elle se lirait comme celle du second membre : elle reste dans les données)
        elif sym:
            tc = trois_colonnes(expr)
        if tc:
            lignes.append(Ligne(*tc))
        else:
            if sym:
                non_decoupees.append(expr)
            lignes.append(Ligne(expr, pleine=True))
        for n in notes:
            lignes.append(Ligne(n, note=True))
        if tableau and not tableau_pose and sym in sens:
            lignes.append(tableau)
            tableau_pose = True
    if tableau and not tableau_pose:
        lignes.append(tableau)
    donnees = [s + " = " + v for s, v in nommees if s not in employees] + libres
    # la dernière ligne nette
    fin = None
    if eta:
        if sans_taux:
            t = masquer_taux(eta)
            cote = re.split(r"\s+(?:≤|>)\s+", t, maxsplit=1)
            if len(cote) == 2:
                fin = Ligne(nom, "sollicitant : " + cote[0], "résistant : " + cote[1], gras=True)
            else:
                fin = Ligne(t, gras=True, pleine=True)
        else:
            tc = trois_colonnes(_FIN_TAUX.sub("", eta))
            if tc and tc[0] == "η":
                fin = Ligne(eta_formule or "η", tc[1], tc[2], gras=True)
            else:
                fin = Ligne(eta, gras=True, pleine=True)
    if eta_formule and (sans_taux or fin is None or not fin.gauche.startswith("η = ")):
        lignes.append(Ligne(eta_formule, pleine=True))
    return " · ".join(donnees), lignes, fin, non_decoupees


# ====================================================================== la mise en page
class NoteA3:
    """Compose les pages A3 d'une ``Page`` sur un ``ndc_pdf.kit.Doc`` (dont la première page est ouverte, en A3
    paysage). Après ``construire`` : ``warnings`` (débordements : vide si tout tient), ``blocs_imprimes`` (les clés,
    dans l'ordre), ``lignes_imprimees`` (les lignes de calcul), ``pages``."""

    def __init__(self, page: Page, sans_taux=False, style=None):
        self.P, self.sans_taux = page, bool(sans_taux)
        self.S = style or Encre()
        self.warnings, self.blocs_imprimes = [], []
        self.lignes_imprimees, self.pages = 0, 1

    # ------------------------------------------------------------ petits outils
    def _titre_section(self, d, fr, txt):
        S = self.S
        fr.down(S_SECTION + 6)
        d.t(fr.x, fr.y, txt.upper(), S.f_v, S_SECTION, S.acc, track=1.2)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def _titre_numerote(self, d, fr, num, txt, dessiner=True):
        S = self.S
        fr.down(S_TITRE + 5)
        if dessiner:
            d.t(fr.x, fr.y, str(num), S.f_h, S_TITRE, S.acc)
            d.t(fr.x + 17, fr.y, txt, S.f_h, S_TITRE, S.acc)
        fr.down(3.5)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.6)

    def _texte(self, d, fr, txt, police, taille, couleur, dessiner=True, lead=None, retrait=0):
        lead = lead or taille * 1.33
        for ln in d.wrap(txt, police, taille, fr.w - retrait):
            fr.down(lead)
            if dessiner:
                d.t(fr.x + retrait, fr.y, ln, police, taille, couleur)

    def _tableau(self, d, fr, tab, dessiner=True):
        S = self.S
        n = len(tab.entetes)
        larg = tab.largeurs or ([0.34] + [(0.66 / (n - 1))] * (n - 1) if n > 1 else [1.0])
        ws = [fr.w * f for f in larg]
        xs = [fr.x + sum(ws[:i]) for i in range(n)]
        fr.down(LEAD_TAB)
        if dessiner:
            for i, (ent, x, w) in enumerate(zip(tab.entetes, xs, ws)):
                dr = i in tab.droite
                d.t(x + (w - 3 if dr else 0), fr.y, ent, BOLD, S_TAB - 0.6, S.mut, "right" if dr else "left")
        fr.down(2.6)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.45)
        for k, cells in enumerate(tab.lignes):
            rendus = [d.wrap(str(c), S.f_b, S_TAB, w - 5) or [""] for c, w in zip(cells, ws)]
            h = max(len(r) for r in rendus) * LEAD_TAB
            fr.down(LEAD_TAB)
            if dessiner:
                for i, (r, x, w) in enumerate(zip(rendus, xs, ws)):
                    dr = i in tab.droite
                    etat = tab.etat[k] if (tab.etat and i == n - 1) else None
                    for j, ln in enumerate(r):
                        if etat is not None:
                            d.t(x + w - 3, fr.y - j * LEAD_TAB, ln, BOLD, S_TAB, S.ok if etat else S.ko, "right")
                        else:
                            d.t(x + (w - 3 if dr else 0), fr.y - j * LEAD_TAB, ln, S.f_b, S_TAB, S.ink,
                                "right" if dr else "left")
            fr.down(h - LEAD_TAB + 2.2)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        fr.down(2)

    def _ligne(self, d, fr, L, dessiner=True):
        """Une ligne de calcul aux trois colonnes alignées : la colonne du milieu commence à ``X_MILIEU`` de la
        largeur, le résultat est aligné à droite ; une gauche longue passe à la ligne dans SA colonne."""
        S = self.S
        if L.note:
            self._texte(d, fr, L.gauche, S.f_b, S_REF + 0.4, S.mut, dessiner, lead=LEAD - 1.4, retrait=8)
            return
        f_g = BOLD if L.gras else S.f_b
        if L.pleine:
            self._texte(d, fr, L.gauche, f_g, S_CORPS, S.ink, dessiner, lead=LEAD)
            self.lignes_imprimees += dessiner
            return
        x_m = fr.x + fr.w * X_MILIEU
        w_d = d.w(L.droite, BOLD, S_CORPS) if L.droite else 0.0
        fin_m = fr.x1 - (w_d + 8 if L.droite else 0)
        if L.milieu:
            g = d.wrap(L.gauche, f_g, S_CORPS, x_m - fr.x - 8) if L.gauche else [""]
            m = d.wrap(L.milieu, S.f_b, S_CORPS, fin_m - x_m)
        else:
            g = d.wrap(L.gauche, f_g, S_CORPS, fin_m - fr.x - 4) if L.gauche else [""]
            m = []
        n = max(len(g), len(m), 1)
        fr.down(LEAD)
        if dessiner:
            for i, ln in enumerate(g):
                d.t(fr.x, fr.y - i * LEAD, ln, f_g, S_CORPS, S.ink)
            for i, ln in enumerate(m):
                d.t(x_m, fr.y - i * LEAD, ln, BOLD if L.gras else S.f_b, S_CORPS, S.ink)
            if L.droite:
                d.t(fr.x1, fr.y - (n - 1) * LEAD, L.droite, BOLD, S_CORPS, S.ink, "right")
            self.lignes_imprimees += 1
        fr.down((n - 1) * LEAD)

    # ------------------------------------------------------------ un bloc
    def _verdict(self, b):
        """(taux ou None, verdict, couleur) à droite du titre."""
        S = self.S
        col = S.ok if b.ok else S.ko
        taux = None if (self.sans_taux or b.eta is None) else pct(b.eta, 1)
        return taux, verdict(b.ok), col

    def _bloc(self, d, fr, b, dessiner=True):
        """Dessine (ou mesure, ``dessiner=False``) le bloc ``b`` dans la colonne ``fr`` ; rend sa hauteur."""
        S = self.S
        y0 = fr.y
        taux, vtxt, col = self._verdict(b)
        w_v = d.w(vtxt, BOLD, S_TITRE)
        w_t = d.w(taux, BOLD, S_TITRE) + 12 if taux else 0
        w_g = d.w("dimensionnant", S.f_b, S_REF) + 10 if b.gouverne else 0
        x_titre = fr.x + 19
        place = fr.x1 - w_v - w_t - w_g - 10 - x_titre
        titre = d.fit(b.titre, S.f_h, S_TITRE, place)
        w_ti = d.w(titre, S.f_h, S_TITRE)
        ref_meme_ligne = d.w(b.ref, S.f_b, S_REF) <= place - w_ti - 8
        fr.down(S_TITRE + 6)
        if dessiner:
            d.t(fr.x, fr.y, str(b.numero), S.f_h, S_TITRE, S.acc)
            d.t(x_titre, fr.y, titre, S.f_h, S_TITRE, S.acc)
            if ref_meme_ligne:
                d.t(x_titre + w_ti + 7, fr.y + 0.6, b.ref, S.f_b, S_REF, S.mut)
            d.t(fr.x1, fr.y, vtxt, BOLD, S_TITRE, col, "right")
            if taux:
                d.t(fr.x1 - w_v - 12, fr.y, taux, BOLD, S_TITRE, col, "right")
            if b.gouverne:
                d.t(fr.x1 - w_v - w_t - 8, fr.y + 0.6, "dimensionnant", S.f_b, S_REF, S.acc, "right")
        if not ref_meme_ligne:
            fr.down(S_REF + 2.5)
            if dessiner:
                d.t(x_titre, fr.y, d.fit(b.ref, S.f_b, S_REF, fr.x1 - x_titre), S.f_b, S_REF, S.mut)
        fr.down(3.2)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.acc, "#FFFFFF", 0.35), 0.6)
        fr.down(1.5)
        if b.ou:
            self._texte(d, fr, b.ou, S.f_b, S_CORPS, S.ink, dessiner, lead=LEAD)
        if b.donnees:
            self._texte(d, fr, "Données : " + b.donnees, S.f_b, S_CORPS - 0.4, S.mut, dessiner, lead=LEAD - 0.6)
        for x in b.lignes:
            if isinstance(x, Tableau):
                self._tableau(d, fr, x, dessiner)
            else:
                self._ligne(d, fr, x, dessiner)
        if b.fin:
            fr.down(1.5)
            self._ligne(d, fr, b.fin, dessiner)
        fr.down(ESPACE_BLOC)
        return y0 - fr.y

    def _hauteur(self, d, fr, quoi):
        essai = Frame(fr.x, fr.y, fr.w, -10000)
        if quoi[0] == "groupe":
            return self._groupe(d, essai, quoi[1], dessiner=False)
        if quoi[0] == "bloc":
            return self._bloc(d, essai, quoi[1], dessiner=False)
        return self._recap(d, essai, dessiner=False)

    def _groupe(self, d, fr, titre, dessiner=True):
        S = self.S
        y0 = fr.y
        fr.down(S_GROUPE + 7)
        if dessiner:
            d.t(fr.x + fr.w / 2, fr.y, titre.upper(), S.f_v, S_GROUPE, S.acc, "center", track=1.3)
        fr.down(4)
        return y0 - fr.y

    # ------------------------------------------------------------ le récapitulatif
    def _recap(self, d, fr, dessiner=True):
        S = self.S
        y0 = fr.y
        blocs = [b for g in self.P.groupes for b in g.blocs]
        self._titre_numerote(d, fr, self._num_recap, "Récapitulatif", dessiner)
        if self.sans_taux:
            ent, larg, dr = ["N°", "Vérification", "Ed", "Rd", ""], [0.07, 0.49, 0.16, 0.18, 0.10], (0, 2, 3)
            lignes = [[str(b.numero), b.titre, b.ed, b.rd, verdict(b.ok)] for b in blocs]
        else:
            ent, larg, dr = (["N°", "Vérification", "Ed", "Rd", "taux", ""], [0.07, 0.42, 0.14, 0.16, 0.11, 0.10],
                             (0, 2, 3, 4))
            lignes = [[str(b.numero), b.titre, b.ed, b.rd, pct(b.eta, 1), verdict(b.ok)] for b in blocs]
        self._tableau(d, fr, Tableau(ent, lignes, droite=dr, largeurs=larg, etat=[b.ok for b in blocs]), dessiner)
        # les lignes de fin (pinces, taux maximal, dimensionnant) : sur toute la largeur, le verdict à droite
        x_v = fr.x + fr.w * larg[0]
        for txt, ok in self.P.recap_fin:
            vt = "" if ok is None else verdict(ok)
            ls = d.wrap(txt, BOLD, S_TAB, fr.x1 - x_v - d.w(vt, BOLD, S_TAB) - 10)
            for j, ln in enumerate(ls):
                fr.down(LEAD_TAB)
                if dessiner:
                    d.t(x_v, fr.y, ln, BOLD, S_TAB, S.ink)
                    if vt and j == 0:
                        d.t(fr.x1 - 3, fr.y, vt, BOLD, S_TAB, S.ok if ok else S.ko, "right")
            fr.down(2.2)
            if dessiner:
                d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
        if self.P.sans_objet:
            fr.down(1)
            self._texte(d, fr, "Sans objet dans ce cas (non vérifié, hors verdict) : " + " · ".join(self.P.sans_objet)
                        + ".", S.f_b, S_REF + 0.5, S.mut, dessiner, lead=LEAD - 1.6)
        fr.down(ESPACE_BLOC)
        return y0 - fr.y

    # ------------------------------------------------------------ la colonne grise
    def _colonne_grise(self, d, x, top, w):
        S, P = self.S, self.P
        d.box(x, BAS, w, top - BAS, fill=S.panel)
        fr = Frame(x + PAD, top - 2, w - 2 * PAD, BAS + 4)
        self._titre_numerote(d, fr, 1, "Limites")
        self._tableau(d, fr, P.limites)
        # les dessins prennent la place que laissent pinces et hypothèses (mesurées d'abord)
        essai = Frame(fr.x, 0, fr.w, -10000)
        if P.pinces:
            self._titre_section(_Muet(d), essai, "x")
            self._tableau(d, essai, P.pinces, dessiner=False)
        if P.hypotheses:
            self._titre_section(_Muet(d), essai, "x")
            for h in P.hypotheses:
                self._texte(d, essai, h, S.f_b, 6.9, S.ink, False, lead=8.9)
        reste = fr.room() - (0 - essai.y) - len(P.dessins) * (S_SECTION + 9) - 4
        hauteurs = []
        for _titre, dessin in P.dessins:
            vx, vy, vw, vh = dessin.viewbox
            hauteurs.append(fr.w * vh / vw)
        total = sum(hauteurs)
        k = min(1.0, reste / total) if total > 0 else 0
        for (titre, dessin), h in zip(P.dessins, hauteurs):
            h *= k
            self._titre_section(d, fr, titre)
            fr.down(h)
            P.peindre(d, dessin, fr.x, fr.y, fr.w, h - 2)
        if P.pinces:
            self._titre_section(d, fr, "Pinces et entraxes — EN 1993-1-8 Tab. 3.3 (mm)")
            self._tableau(d, fr, P.pinces)
        if P.hypotheses:
            self._titre_section(d, fr, "Hypothèses")
            for h in P.hypotheses:
                self._texte(d, fr, h, S.f_b, 6.9, S.ink, lead=8.9)
        if fr.overflow() > 1.0:
            self.warnings.append(f"colonne grise : {fr.overflow():.0f} pt")

    # ------------------------------------------------------------ pages
    def _bandeau_suite(self, d):
        S, doc = self.S, self.P.doc
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8,
            S.mut, "right")
        y -= 15
        d.t(M, y, self.P.titre + " — suite", S.f_h, 12.5, S.ink)
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        return y - 6

    def _pied(self, d):
        S = self.S
        for i, txt in enumerate(self.P.pied[:2]):
            d.t(M, 26 - i * 8, d.fit(txt, S.f_b, 6.0, d.W - 2 * M - 40), S.f_b, 6.0, S.mut)
        d.t(d.W - M, 18, "page " + str(self.pages), S.f_b, 6.0, S.mut, "right")

    def _cadres(self, top, xs, w, bas_dernier=BAS):
        """Les colonnes encadrées ; chaque cadre est tracé quand il reçoit son premier élément (``_tracer``) : une
        page de suite ne montre pas de cadre vide."""
        frames = []
        for i, x in enumerate(xs):
            bas = bas_dernier if i == len(xs) - 1 else BAS
            fr = Frame(x + PAD, top - 3, w - 2 * PAD, bas + 4)
            fr.boite = (x, bas, w, top - bas)
            frames.append(fr)
        return frames

    def _tracer(self, d, fr):
        if getattr(fr, "boite", None):
            x, y, w, h = fr.boite
            d.box(x, y, w, h, stroke=mix(self.S.acc, "#FFFFFF", 0.45), lw=0.8)
            fr.boite = None

    def construire(self, d):
        S, P = self.S, self.P
        W = d.W
        n = 2
        for g in P.groupes:
            for b in g.blocs:
                b.numero = n
                n += 1
        self._num_recap = n
        top = P.bandeau(d) - 4
        self._colonne_grise(d, M, top, L_GAUCHE)
        w_c = (W - 2 * M - L_GAUCHE - 2 * GAP) / 2
        xs = [M + L_GAUCHE + GAP, M + L_GAUCHE + GAP + w_c + GAP]
        h_concl = 0.0
        if P.conclusion:
            h_concl = P.conclusion(d, xs[-1], w_c)
        frames = self._cadres(top, xs, w_c, BAS + (h_concl + 6 if h_concl else 0))
        self._pied(d)
        # le flux : groupes, blocs, récapitulatif — un bloc n'est jamais coupé, jamais retiré
        flux = []
        for g in P.groupes:
            flux.append(("groupe", g.titre))
            flux += [("bloc", b, g.titre) for b in g.blocs]
        flux.append(("recap",))
        i, groupe_courant = 0, None
        fr = frames[0]
        k = 0
        while k < len(flux):
            quoi = flux[k]
            h = self._hauteur(d, fr, quoi)
            if quoi[0] == "groupe" and k + 1 < len(flux):
                h += self._hauteur(d, fr, flux[k + 1])      # un titre de groupe reste avec son premier bloc
            if not fr.fits(h) and fr.y < fr.top - 8:
                i += 1
                if i >= len(frames):                         # une page de SUITE : trois colonnes encadrées
                    d.new_page(A3L)
                    self.pages += 1
                    top = self._bandeau_suite(d) - 4
                    w3 = (W - 2 * M - 2 * GAP) / 3
                    frames = self._cadres(top, [M + j * (w3 + GAP) for j in range(3)], w3)
                    self._pied(d)
                    i = 0
                fr = frames[i]
                if quoi[0] == "bloc" and groupe_courant:
                    self._tracer(d, fr)
                    self._groupe(d, fr, groupe_courant + " (suite)")
                continue
            self._tracer(d, fr)
            if quoi[0] == "groupe":
                groupe_courant = quoi[1]
                self._groupe(d, fr, quoi[1])
            elif quoi[0] == "bloc":
                self._bloc(d, fr, quoi[1])
                self.blocs_imprimes.append(quoi[1].cle)
            else:
                self._recap(d, fr)
            if fr.overflow() > 1.0:
                self.warnings.append(f"cadre {i + 1}, page {self.pages} : {fr.overflow():.0f} pt")
            k += 1
        return self.warnings


class _Muet:
    """Un ``Doc`` qui mesure sans dessiner (les hauteurs de la colonne grise)."""

    def __init__(self, d):
        self._d = d

    def __getattr__(self, nom):
        if nom in ("t", "line", "box"):
            return lambda *a, **k: None
        return getattr(self._d, nom)
