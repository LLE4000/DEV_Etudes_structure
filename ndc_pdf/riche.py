# -*- coding: utf-8 -*-
r"""riche.py — texte courant avec des symboles COMPOSÉS, et les substitutions en typographie.

Un texte riche est une chaîne dont les segments entre « $ » sont composés par ``mathx`` (indices,
exposants, italiques, romain pour les mots) à la taille et dans la couleur du texte qui les
entoure : « la portée $L$ = 900 mm », « $q_h$ — charge linéaire horizontale »,
« $σ_{adm}$ = 160 N/mm² ». Le reste est du texte ordinaire, dans la police donnée ; un segment
composé est un mot insécable, le repli se fait sur les espaces du texte.

``tex(s)`` traduit la notation des substitutions du kit des assemblages (« W_el,y », « P₁ »,
« √(…) », « t_p² », « 10³ », « ^1,5 ») vers le mini-LaTeX de mathx ; ``auto(s)`` compose, dans
un texte ordinaire, les mots qui sont des symboles indicés (« q_h », « N_Rd », « F_t,Rd/γ_F ») ;
``formule_calee`` pose une substitution « a = b = c » avec son résultat « = r » calé à droite,
repliée puis réduite si elle est trop longue.
"""
import re

from . import coupures as CP
from . import mathx as M
from . import releve_textes as RT
from .fonts import string_width

_SEG = re.compile(r"\$([^$]+)\$")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_RUN = r"[^\W_]+(?:,[^\W_]+)*"
_RE_SUP = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_RE_SUB = re.compile(r"([₀₁₂₃₄₅₆₇₈₉]+)")
_RE_IND = re.compile(r"_(" + _RUN + r")")
_RE_EXP = re.compile(r"\^(\d+(?:,\d+)?)")
_RE_SYM = re.compile(r"^[^\W\d_]{1,3}_" + _RUN + r"(?:/[^\W\d_]{1,3}_" + _RUN + r")?$")
_PONCT = ",;:.)"


# ------------------------------------------------------------------ notation → mini-LaTeX
def _racines(s):
    """« √(…) » et « √3 » → ``\\sqrt{…}`` (parenthèses équilibrées)."""
    out, i = "", 0
    while True:
        j = s.find("√", i)
        if j < 0:
            return out + s[i:]
        out += s[i:j]
        k = j + 1
        if k < len(s) and s[k] == "(":
            depth, m = 0, k
            while m < len(s):
                if s[m] == "(":
                    depth += 1
                elif s[m] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                m += 1
            out += r"\sqrt{" + s[k + 1:m] + "}"
            i = m + 1
        else:
            m = k
            while m < len(s) and (s[m].isalnum() or s[m] in ",."):
                m += 1
            out += r"\sqrt{" + s[k:m] + "}"
            i = m


_RE_ARGUMENT = re.compile(r"(?<!\w)(max|min)\(|\(|\)|,\s+")


def arguments(s):
    """Dans un min() ou un max(), les arguments séparés par « ; » : la virgule décimale ne s'y confond plus — « η = max(0,0183, 0,5827,
    0,6373) » (garde-corps), « max(69/3, 34/3 + 200/2/450/100) » (fondations de grue). La règle des notes A3 de l'acier
    (``acier/note_a3/developpement._sep``) et de la note du bois, que les deux notes du kit des substitutions ne suivaient pas
    (lot DH, étape 5) ; l'écran a la sienne (``api_web/commun.arguments``). Une virgule hors d'un min ou d'un max reste."""
    pile = []

    def un(m):
        t = m.group(0)
        if t[0] == ",":
            return " ; " if pile and pile[-1] else t
        if t == ")":
            del pile[-1:]
        else:
            pile.append(m.group(1))
        return t
    return _RE_ARGUMENT.sub(un, s or "")


def tex(s):
    """La notation des substitutions (« W_el,y », « P₁ », « t_p² », « 10⁶ », « √(…) ») en mini-LaTeX ; les arguments d'un min ou
    d'un max séparés par « ; » (``arguments``)."""
    if not s:
        return ""
    s = _racines(arguments(s))
    s = _RE_SUP.sub(lambda m: "^{" + m.group(1).translate(_SUP) + "}", s)
    s = _RE_SUB.sub(lambda m: "_{" + m.group(1).translate(_SUB) + "}", s)
    s = _RE_EXP.sub(r"^{\1}", s)
    s = _RE_IND.sub(r"_{\1}", s)
    return s.replace("π", r"\rm{π}")


_RE_AUTO = re.compile(r"(?<![\w$])([^\W\d_]{1,3}_" + _RUN + r"(?:/[^\W\d_]{1,3}_" + _RUN + r")?[⁰¹²³⁴⁵⁶⁷⁸⁹]?)(?![^\W_])")


def auto(s):
    """Compose, dans un texte ordinaire, les symboles indicés qu'il contient — un mot entier
    (« q_h », « N_Rd », « F_t,Rd/γ_F ») ou la fin d'un mot (« M/W_el », « ±e_x/2 », « b_eff·t_p² »).

    Un texte qui porte DÉJÀ un segment composé (« … flèche ≤ (H + $d_h$)/100 ») garde ce segment et compose les autres
    symboles autour (lot DH, étape 5, S3 point 5 : avant, un seul « $ » laissait tout le texte brut — la méthode du
    garde-corps en fixation latérale imprimait « σ_adm = f_y/1,5 », « W_el », « A_v »)."""
    if not s or "_" not in s:
        return s
    if "$" not in s:
        return _composer(s)
    return "".join("$" + t + "$" if comp else _composer(t) for comp, t in segments(s))


def _composer(t):
    return _RE_AUTO.sub(lambda m: "$" + tex(m.group(1)) + "$", t)


# ------------------------------------------------------------------ texte riche
_cache = {}


def noeud(t):
    n = _cache.get(t)
    if n is None:
        n = M.parse(t)
        _cache[t] = n
    return n


def segments(s):
    """[(est_composé, texte), …] : les segments « $…$ » et le texte entre eux."""
    out, i = [], 0
    for m in _SEG.finditer(s):
        if m.start() > i:
            out.append((False, s[i:m.start()]))
        out.append((True, m.group(1)))
        i = m.end()
    if i < len(s):
        out.append((False, s[i:]))
    return out


def jetons(s):
    """Les mots d'un texte riche : [[est_composé, texte, espace_après], …] ; un segment composé est un mot."""
    out = []
    for comp, t in segments(s):
        if comp:
            out.append([True, t, False])
            continue
        parts = t.split(" ")
        for k, mot in enumerate(parts):
            if mot:
                out.append([False, mot, False])
            if k < len(parts) - 1 and out:
                out[-1][2] = True
    return out


def _w(jeton, font, size, ms):
    comp, t, _ = jeton
    return M.width(noeud(t), ms, size) if comp else string_width(t, font, size)


def largeur_ligne(ligne, font, size, ms):
    sp = string_width(" ", font, size)
    w = 0.0
    for i, j in enumerate(ligne):
        w += _w(j, font, size, ms)
        if j[2] and i < len(ligne) - 1:
            w += sp
    return w


def largeur(s, font, size, ms):
    return largeur_ligne(jetons(s), font, size, ms)


def envelopper(s, font, size, ms, width):
    """Les lignes (listes de jetons) d'un texte riche replié sur ``width`` : aux seules espaces que LA règle des
    coupures permet (``ndc_pdf.coupures``, convention ``TETE`` : × + − ouvrent la ligne suivante), glouton comme avant ;
    jamais entre deux jetons collés (« $L$/2 » est un mot) ; un groupe plus large que la ligne passe par le repli de
    secours de la règle (lot DH, étape 3), jusqu'à son dernier cran : une formule d'un seul tenant coupée à un signe,
    qui ouvre la ligne suivante (R3, 18/12/2026)."""
    sp = string_width(" ", font, size)
    largeurs = {}

    def w_(j):
        k = (j[0], j[1])
        v = largeurs.get(k)
        if v is None:
            v = largeurs[k] = _w(j, font, size, ms)
        return v

    def tient(ligne):
        # la largeur posée de la ligne (``largeur_ligne`` : l'espace qui suit le dernier jeton ne compte pas)
        w = 0.0
        for i, j in enumerate(ligne):
            w += w_(j)
            if j[2] and i < len(ligne) - 1:
                w += sp
        return w <= width + 0.01

    lignes = CP.replier(jetons(s), tient, CP.TETE, texte=_lisible, espace=lambda j: j[2],
                        insecables=lambda j: [] if j[0] else CP.positions_insecables(j[1]),
                        scinder=_scinder, signes=lambda j: [] if j[0] else CP.positions_signes(j[1]), couper=_couper_signe)
    if RT.ACTIF is not None:                     # le relevé des gardes des notes (éteint : rien)
        RT.ACTIF.repli("riche", [texte_jetons(l) for l in lignes], font, size, width, jetons=lignes)
    return lignes


def _lisible(j):
    """Le texte d'un jeton tel que l'œil le lit (la règle des coupures le lit) : un segment composé sans son balisage."""
    return CP.lisible(j[1]) if j[0] else j[1]


def _scinder(j, k):
    """Un jeton de texte coupé à son insécable ``k`` (le dernier recours du repli de secours) : (tête, queue)."""
    return [False, j[1][:k], True], [False, j[1][k + 1:], j[2]]


def _couper_signe(j, k):
    """(R3) Un jeton de texte coupé à son signe ``k`` par le dernier cran du repli de secours (une formule d'un seul tenant
    plus large que la ligne) : (tête collée, queue) — le signe OUVRE la queue (convention ``TETE`` du texte riche, D1) ;
    un segment composé (« $…$ ») ne se coupe jamais (``signes`` n'en donne aucun)."""
    return [False, j[1][:k], False], [False, j[1][k:], j[2]]


def texte_jetons(ligne):
    """Une ligne de jetons écrite en texte riche (« $…$ » autour d'un segment composé) : ce que le relevé note."""
    out = ""
    for i, (comp, t, esp) in enumerate(ligne):
        out += ("$" + t + "$" if comp else t) + (" " if esp and i < len(ligne) - 1 else "")
    return out


def ajuster(s, font, size, ms, width, libre=False):
    """La première ligne d'un texte riche, tronquée avec « … » si elle dépasse ``width`` — RÉSERVÉ, comme ``kit.fit``, à
    un champ LIBRE d'identification d'un cartouche (``libre`` : déclaré par la mise en page qui le pose)."""
    js = jetons(s)
    if largeur_ligne(js, font, size, ms) <= width:
        return js
    while js and largeur_ligne(js + [[False, "…", False]], font, size, ms) > width:
        js = js[:-1]
    if RT.ACTIF is not None:
        RT.ACTIF.tronque("riche", s, texte_jetons(js + [[False, "…", False]]), font, size, width, libre=libre)
    return js + [[False, "…", False]]


def dessiner(d, x, y, ligne, font, size, col, ms, align="left"):
    """Dessine une ligne de jetons (x = bord gauche, y = ligne de base) ; renvoie sa largeur."""
    sp = string_width(" ", font, size)
    w = largeur_ligne(ligne, font, size, ms)
    if align == "right":
        x -= w
    elif align == "center":
        x -= w / 2.0
    if RT.ACTIF is not None:
        RT.ACTIF.ligne("riche", d.c, x, y, texte_jetons(ligne), size, font, ref=ligne)
    for i, (comp, t, esp) in enumerate(ligne):
        if comp:
            x += M.draw(d.c, noeud(t), x, y, ms, size)
        else:
            d.t(x, y, t, font, size, col)
            x += string_width(t, font, size)
        if esp and i < len(ligne) - 1:
            x += sp
    return w


def texte(d, x, y, s, font, size, col, ms, align="left", width=None, libre=False):
    """Un texte riche sur une ligne (tronqué à ``width`` s'il est donné ; ``libre`` : un champ libre d'identification)."""
    ligne = ajuster(s, font, size, ms, width, libre=libre) if width is not None else jetons(s)
    return dessiner(d, x, y, ligne, font, size, col, ms, align)


def paragraphe(d, fr, s, font, size, col, ms, lead=1.32, indent=0, max_lignes=None):
    """Un texte riche replié dans la colonne ; renvoie le nombre de lignes."""
    lignes = envelopper(s, font, size, ms, fr.w - indent)
    if max_lignes:
        lignes = lignes[:max_lignes]
    for l in lignes:
        descendre(fr, size * lead, profil_ligne(l, font, size, ms, fr.x + indent), size)
        dessiner(d, fr.x + indent, fr.y, l, font, size, col, ms)
    return len(lignes)


# ------------------------------------------------------------------ substitutions
_OPERATEURS = ("=", "+", "−", "-", "×", "·", "/")


def _mots(s):
    """Les mots d'une expression en mini-LaTeX : coupée sur ses espaces, hors des accolades (``\res{12,3 kN}`` est un mot)."""
    out, cur, prof = [], "", 0
    for ch in s:
        if ch == "{":
            prof += 1
        elif ch == "}":
            prof -= 1
        if ch == " " and prof == 0:
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def _appariees(ligne):
    """Une ligne coupée DANS une parenthèse n'a plus les siennes par paires : toutes y sont alors écrites en glyphes
    simples — le compositeur, lui, fermerait seul celle qui reste ouverte."""
    ligne = ligne.replace("\\t{(}", "(").replace("\\t{)}", ")")       # une ligne déjà passée ici : on repart de ses parenthèses
    prof = 0
    for ch in ligne:
        if ch == "(":
            prof += 1
        elif ch == ")":
            prof -= 1
            if prof < 0:
                break
    if prof == 0:
        return ligne
    return ligne.replace("(", "\\t{(}").replace(")", "\\t{)}")


def _couper(ligne, large, avail, dx, retrait):
    """Une ligne plus longue que la colonne, coupée DEVANT un opérateur (« = », « + », « − », « × », « / ») : [(texte,
    retrait)] — la première garde son retrait ``dx``, les suivantes commencent par l'opérateur, un cran plus loin."""
    termes = []                                   # un opérateur et ce qui le suit, jusqu'à l'opérateur suivant
    for m in _mots(ligne):
        if m in _OPERATEURS or not termes:
            termes.append(m)
        else:
            termes[-1] += " " + m
    out, cur, x = [], termes[0], dx
    for t in termes[1:]:
        cand = cur + " " + t
        if large(_appariees(cand)) <= avail - x:
            cur = cand
        else:
            out.append((_appariees(cur), x))
            cur, x = t, dx + retrait
    out.append((_appariees(cur), x))
    return out


def _lignes(parts, res, ms, size, avail, retrait, couper):
    """Les lignes d'une substitution repliée sur ses « = » : [(texte, retrait)]. ``couper`` : une ligne qui dépasse encore
    la colonne est coupée devant un opérateur (``_couper``), et le membre suivant la rejoint s'il y tient."""
    morceaux = [p for p in parts if p] + ([res] if res else [])
    if not morceaux:
        return []

    def large(t):
        return M.width(noeud(t), ms, size)

    lignes, cur = [], morceaux[0]
    for p in morceaux[1:]:
        cand = cur + " = " + p
        if large(cand) <= avail - (retrait if lignes else 0.0):
            cur = cand
        else:
            lignes.append(cur)
            cur = "= " + p
    lignes.append(cur)
    simples = [(l, retrait if i else 0.0) for i, l in enumerate(lignes)]
    if not couper:
        return simples
    out = []
    for l, dx in simples:
        if out and out[-1][2] and large(_appariees(out[-1][0] + " " + l)) <= avail - out[-1][1]:
            out[-1] = (_appariees(out[-1][0] + " " + l), out[-1][1], True)     # le membre suivant tient au bout de la coupe
        elif large(l) > avail - dx:
            out += [(t, x, True) for t, x in _couper(l, large, avail, dx, retrait)]
        else:
            out.append((l, dx, False))
    return [(t, x) for t, x, _coupee in out]


def lignes_suite(parts, res, ms, size, avail, retrait=8.0, couper=False):
    """Les lignes d'une substitution « a = b = c = r » repliée sur ses « = » (``formule_calee``, cale « suite ») : la
    première, puis les suivantes — chacune commence par « = » et se pose en retrait de ``retrait``. ``parts`` et ``res``
    en mini-LaTeX ; ``avail`` : la largeur disponible ; ``couper`` : comme ``formule_calee``. Ce sont les lignes que
    ``formule_calee`` dessine ; celui qui doit connaître la HAUTEUR d'une substitution avant de la poser (une colonne qui
    bascule) la demande à ``hauteur_suite``."""
    return [t for t, _dx in _lignes(parts, res, ms, size, avail, retrait, couper)]


JEU_ENCRE = 0.14                # (corps) le blanc gardé entre l'encre d'une ligne et celle de la suivante
JEU_ETIQUETTE = 0.28            # … et sous une étiquette ou un filet : plus, sinon la barre d'un radical la souligne


def avance(dessus, dessous, pas, size, jeu=JEU_ENCRE):
    """L'avance d'une ligne à la suivante : ``pas``, ou plus quand l'encre de l'une toucherait celle de l'autre — une barre de
    radical sous un indice, sous une étiquette (lot DH, étape 5, E2 ; reliquat 56 : l'interligne était fixe). ``dessus`` et
    ``dessous`` : les profils des deux lignes (``mathx.profil``) ; seuls comptent les signes qui se surplombent."""
    besoin = max((bas + haut for a0, a1, _h, bas in dessus for b0, b1, haut, _b in dessous if a0 < b1 + 0.4 and b0 < a1 + 0.4), default=0.0)
    return max(pas, besoin + jeu * size)


def descendre(fr, pas, profil, size):
    """Le cadre avance d'une ligne (``avance``), dont ``profil`` est l'encre, sous celle qu'on vient d'y poser."""
    y_prec, dessus = fr.encre
    if y_prec == fr.y:
        fr.down(avance(dessus, profil, pas, size))
    else:                                       # autre chose l'a précédée (une étiquette, un filet) : rien ne pend sous lui
        fr.down(avance([(fr.x, fr.x1, 0.0, 0.0)], profil, pas, size, JEU_ETIQUETTE))
    fr.encre = (fr.y, profil)
    return fr.y


def profil_ligne(ligne, font, size, ms, x=0.0):
    """L'encre d'une ligne de jetons (``envelopper``) posée en ``x`` : son texte et ses symboles composés."""
    out, sp = [], string_width(" ", font, size)
    for i, (comp, t, esp) in enumerate(ligne):
        w = _w((comp, t, esp), font, size, ms)
        out += M.profil(noeud(t), ms, size, x) if comp else [(x, x + w, *M.encre_texte(t, size))]
        x += w + (sp if esp and i < len(ligne) - 1 else 0.0)
    return out


def hauteur_suite(parts, res, ms, size, avail, retrait=8.0, couper=False, lead=1.36):
    """La HAUTEUR que ``formule_calee`` (cale « suite ») prend pour poser cette substitution : ses lignes, et ce que l'encre
    d'un radical leur ajoute."""
    h, dessus = 0.0, None
    for t, dx in _lignes(parts, res, ms, size, avail, retrait, couper):
        dessous = M.profil(noeud(t), ms, size, dx)
        h += avance(dessus or [(0.0, avail, 0.0, 0.0)], dessous, size * lead, size, JEU_ENCRE if dessus else JEU_ETIQUETTE)
        dessus = dessous
    return h


def formule_calee(d, fr, parts, res, ms, size, ms_res=None, indent=0, retrait=8, lead=1.36, min_size=5.0, gap=6.0, cale="droite",
                  couper=False):
    """Une substitution « a = b = c » et son résultat « = r ». ``cale`` « suite » : le résultat
    suit le calcul sur la même ligne ; « droite » : il est calé à droite de la colonne (les taux).
    Si la ligne est trop longue, les morceaux passent à la ligne (« = c » en retrait) ; si une
    ligne ne tient toujours pas, elle se réduit jusqu'à ``min_size`` — ou, avec ``couper`` (cale
    « suite »), elle se coupe devant un opérateur et se poursuit un cran plus loin : rien n'est
    réduit tant qu'un opérateur permet de couper."""
    parts = [p for p in parts if p]
    if not parts:
        return fr.y
    avail = fr.w - indent
    msr = ms_res or ms

    def w(t, s, st=ms):
        return M.width(noeud(t), st, s)

    if cale == "suite":
        lignes_s = _lignes(parts, res, msr, size, avail, retrait, couper)
        k_rel = RT.ACTIF.repli("formule", [l for l, _dx in lignes_s], None, size, avail) if RT.ACTIF is not None else None
        for i, (l, dx) in enumerate(lignes_s):
            sz = size
            wl = w(l, sz, msr)
            if wl > avail - dx:
                sz = max(min_size, sz * (avail - dx) / wl)
            descendre(fr, size * lead, M.profil(noeud(l), msr, sz, fr.x + indent + dx), size)
            if RT.ACTIF is not None and k_rel is not None:
                RT.ACTIF.ligne("formule", d.c, fr.x + indent + dx, fr.y, l, sz, ref=(k_rel, i))
            M.draw(d.c, noeud(l), fr.x + indent + dx, fr.y, msr, sz)
        return fr.y
    nres = "= " + res if res else None
    wres = w(nres, size, msr) if nres else 0.0
    lignes, cur = [], parts[0]
    for p in parts[1:]:
        cand = cur + " = " + p
        if w(cand, size) <= avail:
            cur = cand
        else:
            lignes.append(cur)
            cur = "= " + p
    lignes.append(cur)
    last = lignes[-1]
    if nres and len(lignes) == 1 and len(parts) > 1 and w(last, size) + gap + wres > avail:
        i = last.rfind(" = ")
        lignes = [last[:i], "= " + last[i + 3:]]
        last = lignes[-1]
    s_last = size
    if nres and w(last, size) + gap + wres > avail - (retrait if len(lignes) > 1 else 0.0):
        s_last = max(min_size, size * (avail - gap - (retrait if len(lignes) > 1 else 0.0)) / (w(last, size) + wres))
    k_rel = RT.ACTIF.repli("formule", lignes, None, size, avail) if RT.ACTIF is not None else None
    for i, l in enumerate(lignes):
        dern = i == len(lignes) - 1
        dx = retrait if i else 0.0
        sz = s_last if dern else size
        wl = w(l, sz)
        if wl > avail - dx:
            sz = max(min_size, sz * (avail - dx) / wl)
        descendre(fr, size * lead, M.profil(noeud(l), ms, sz, fr.x + indent + dx), size)
        if RT.ACTIF is not None and k_rel is not None:
            RT.ACTIF.ligne("formule", d.c, fr.x + indent + dx, fr.y, l, sz, ref=(k_rel, i))
        M.draw(d.c, noeud(l), fr.x + indent + dx, fr.y, ms, sz)
        if dern and nres:
            M.draw(d.c, noeud(nres), fr.x1 - w(nres, sz, msr), fr.y, msr, sz)
    return fr.y
