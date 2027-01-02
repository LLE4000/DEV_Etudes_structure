# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la PREMIÈRE PAGE QUI SUFFIT (une responsabilité : ce que ``page.Page.synthese`` ajoute à la
mise en page, pour les notes qui la demandent).

Décision du propriétaire du 02/01/2027 (« améliore un peu les 3 moins bonnes notes : soudure, choix de profil et assemblage »,
sur l'avis du même jour et son plan commun) : on lit la note dans l'ordre, et la première page suffit —

1. les DONNÉES en tableau (``donnees`` : libellé, valeur), sous le dessin, dans la colonne grise ;
2. les premiers chapitres du client (les charges, les limites), puis ceux dont la vérification qui décide reprend une valeur ;
3. CELLE QUI DÉCIDE en grand, encadrée (``gouvernante``) : son image, ce qui casse, ses formules ;
4. « Vérifications » (``verifications``) : toutes les vérifications d'un coup d'œil, une ligne chacune — sa petite image
   (``images``), ce qui agit ≤ ce qui résiste, sa barre et son taux, le numéro du chapitre qui la détaille —, celle qui décide en
   tête ; il n'a pas de numéro : il se pose avant elle quand la page 1 ne les porte entiers que dans cet ordre (``_placer``) ;
5. la CONCLUSION, au bas de la dernière colonne de la page 1 (``mise_en_page.NoteA3._conclure``).

Le détail des autres vérifications suit aussitôt, chaque calcul avant celui qui le reprend (``composer.ranger``), et continue dans la
colonne et sur la page suivantes (le propriétaire, le même jour : « il n'y a pas le détail de toutes les lignes de calcul ») : un
chapitre qui n'y tient plus se coupe entre deux lignes plutôt que de laisser un grand blanc (``couler``). « Pour information », en
fin de note, porte le calcul des valeurs que la conclusion cite sans vérification (``composer.informations``). Rien n'est recalculé
ni retiré ; sans les taux, ni barre ni pourcentage. Une note qui ne demande pas ``synthese`` est inchangée."""
from dataclasses import replace

from ndc_pdf.kit import mix
from ndc_pdf import charte as CHARTE
from acier.note_a3 import composer as CO
from acier.note_a3 import images as IM
from acier.note_a3.page import Figure, Ligne, Limites, Sens, Tableau
from acier.note_a3.sans_taux import verdict

S_TAB, LEAD_TAB = CHARTE.A3_TABLEAU, 9.6
S_DECIDE = 1.3 * CHARTE.A3_TITRE     # le taux de la vérification qui décide (son titre, un point de moins)
S_DONNEES = CHARTE.ASM_DONNEES       # le tableau des données : la taille des textes de la colonne grise
BOLD = CHARTE.GRAS
TITRE_DONNEES, TITRE_VERIFICATIONS, TITRE_CONCLUSION = "Données", "Vérifications", "Conclusion"
LECTURE = "le numéro est celui de son chapitre"
SUITE = " (suite)"
DECIDE = "Ce qui décide"
X_VALEUR = 88                        # la colonne des valeurs du tableau des données
W_IMAGE, H_IMAGE, W_BARRE = 17.0, 11.4, 44.0      # une ligne du tableau : son image, sa barre
AERE, SERRE = 5.0, 2.6               # ce que chaque ligne du tableau gagne au plus quand la colonne garde de la place, ou rend au plus
GRANDE = (78.0, 52.0)                # l'image de la vérification qui décide (plus petite quand la page se resserre)
# ce qu'un chapitre passé entier à la colonne suivante peut laisser vide, en part de la colonne ; plus, il se coupe — celle qui décide,
# qu'on lit d'un coup d'œil, moins volontiers —, en gardant au moins quatre lignes de chaque côté
BLANC, BLANC_DECIDE, COUPE_MIN = 0.1, 0.33, 4
TABLE = ("verifications", 0)
TETE = ("gouvernante", "verifications")      # ce que la page 1 doit porter


def qui_decide(P):
    """(le chapitre de la vérification qui décide, le titre de son groupe) ; (None, "") quand rien ne décide."""
    return next(((b, g.titre) for g in P.groupes for b in g.blocs if b.gouverne), (None, ""))


def flux(n):
    """Ce que la page range, dans l'ordre (celui de ``composer.ordre``) : les premiers chapitres, les hypothèses que la colonne grise n'a
    pas gardées, ce dont la vérification qui décide reprend une valeur, elle, le tableau de toutes, puis le détail des autres — chacun avec
    le titre de son groupe."""
    P, (b_, g_) = n.P, qui_decide(n.P)
    avant, apres = ([("bloc", b, titre) for titre, bs in CO.suites(P.groupes, x) for b in bs] for x in (True, False))
    return ([("bloc", b, None) for b in P.chapitres] + [("hypotheses",)] * bool(P.hypotheses and not n.hypotheses_en_colonne) + avant
            + [("gouvernante", b_, g_)] * (b_ is not None) + [TABLE] * bool(P.recap.lignes) + apres)


def couler(n, d):
    """Range la note dans ses colonnes, dans l'ordre de ``flux``, sur autant de pages qu'il en faut. Un chapitre qui n'y tient plus continue
    dans la colonne suivante plutôt que de laisser un grand blanc (``_en_deux``). Le titre d'un groupe précède son premier chapitre, et
    revient, « … (suite) », en tête d'une colonne."""
    file, fr = _placer(n, d, flux(n)), n.disposition[0]["cadres"][0]
    dit, rappel, entiers = None, False, False            # le dernier groupe nommé ; à redire ; la dernière page, où rien ne se coupe
    n._colonne = 1
    while file:
        quoi = file[0]
        g = quoi[2] if quoi[0] == "bloc" else None
        titre = g + (SUITE if g == dit else "") if g and (g != dit or rappel) else None
        pris, h = n._hauteur(d, fr, ("groupe", titre)) if titre else 0.0, n._hauteur(d, fr, quoi)
        if not fr.fits(pris + h):
            deux = None if entiers else _en_deux(n, d, fr, quoi, fr.room() - pris, h)
            if deux:
                file[:1] = deux
                continue
            if fr.y < fr.top - 8:
                cadres = n.disposition[-1]["cadres"]
                i = cadres.index(fr) + 1
                if i == len(cadres):
                    cadres, i = n._page_de_suite(d), 0
                    entiers = equilibrer(n, d, cadres, file, dit)
                fr, n._colonne, rappel = cadres[i], i + (n.pages == 1), True
                continue
        n._tracer(d, fr)
        if titre:
            n._groupe(d, fr, titre)
            dit, rappel = g, False
        y0 = fr.y
        if quoi[0] == "bloc":
            n._bloc(d, fr, quoi[1])
        elif quoi[0] == "gouvernante":
            gouvernante(n, d, fr, *quoi[1:])
        elif quoi[0] == "verifications":
            verifications(n, d, fr, *quoi[1:], vide=_vide(n, d, fr, fr.room() - h, file[1:]))
        elif quoi[0] == "figure":
            n._figure_suite(d, fr, quoi[1], quoi[3])
        else:
            n._hypotheses(d, fr)
            fr.down(h - (y0 - fr.y))
        if quoi[0] == "gouvernante" or g:
            n.blocs_imprimes += [] if quoi[1].suite else [quoi[1].cle, *quoi[1].avec]
        if quoi[0] in TETE:
            n.finie, rappel = n.pages, True
        if fr.overflow() > 1.0:
            n.warnings.append(f"cadre {n._colonne + (n.pages > 1)}, page {n.pages} : {fr.overflow():.0f} pt")
        file.pop(0)


def _apres(n, fr):
    """Les colonnes de la page qui suivent ``fr``."""
    cadres = n.disposition[-1]["cadres"]
    return cadres[cadres.index(fr) + 1:]


def _mesures(n, d, fr, file):
    """De chaque élément de ``file`` : le titre de son groupe, sa hauteur, et s'il est de ceux après lesquels ce titre se redit."""
    return [(q[2] if q[0] == "bloc" else None, n._hauteur(d, fr, q), q[0] in TETE) for q in file]


def _ranges(h_groupe, mesures, places, dit=None, rappel=False):
    """Combien des éléments de ``mesures`` se rangent, sans rien couper, dans des colonnes hautes de ``places`` (comme ``couler``)."""
    k, y = 0, 0.0
    for i, (g, h, tete) in enumerate(mesures):
        t = h_groupe if g and (g != dit or rappel) else 0.0
        if y and y + t + h > places[k]:
            k, y, rappel, t = k + 1, 0.0, True, h_groupe if g else 0.0
        if k == len(places) or y + t + h > places[k]:
            return i
        y += t + h
        dit, rappel = (g, False) if g else (dit, rappel or tete)
    return len(mesures)


def _placer(n, d, file):
    """``file`` avec le tableau de toutes à sa place : après celle qui décide ; avant elle, ou avant ce qu'elle reprend, quand la page 1 ne
    les porte entiers tous les deux que dans cet ordre. Quand elle ne le peut pas : avant ce qu'elle reprend."""
    if TABLE not in file or file[0] == TABLE or file[file.index(TABLE) - 1][0] != "gouvernante":
        return file
    i, cadres = file.index(TABLE), n.disposition[0]["cadres"]
    sans, mesures = file[:i] + file[i + 1:], _mesures(n, d, cadres[0], file)
    t, h_groupe = mesures.pop(i), n._hauteur(d, cadres[0], ("groupe", ""))
    debut = sum(q[0] == "hypotheses" or q[0] == "bloc" and q[2] is None for q in sans)
    for j in (i, i - 1, debut):
        if _ranges(h_groupe, mesures[:j] + [t] + mesures[j:], [f.room() for f in cadres]) > i:
            break
    return sans[:j] + [TABLE] + sans[j:]


def _vide(n, d, fr, reste, file):
    """La place que laisse vide, au bas de la colonne, ce qui suit le tableau de toutes (``reste`` : sous lui)."""
    if not file or reste >= BLANC * (fr.top - fr.bottom):
        return 0.0
    h = n._hauteur(d, fr, file[0]) + (n._hauteur(d, fr, ("groupe", file[0][2])) if file[0][0] == "bloc" and file[0][2] else 0.0)
    return reste if h > reste else 0.0


def _compte(b):
    """Les lignes d'un chapitre (un dessin n'en est pas une)."""
    return sum(0 if isinstance(x, Figure) else 1 + len(x.lignes) if isinstance(x, (Sens, Tableau)) else
               sum(1 + len(us) for _p, us in x.pieces) if isinstance(x, Limites) else 1 for x in b.lignes) + (b.fin is not None)


def _morceaux(x):
    return len(x.pieces) if isinstance(x, Limites) else 1


def _couper(b, k):
    """Le chapitre ``b`` coupé après ses ``k`` premiers morceaux — une ligne, un tableau, un dessin, une pièce d'un tableau de limites."""
    debut, suite = [], []
    for x in b.lignes:
        m = _morceaux(x)
        if k >= m:
            debut.append(x)
        elif k <= 0:
            suite.append(x)
        else:
            debut.append(replace(x, pieces=x.pieces[:k]))
            suite.append(replace(x, pieces=x.pieces[k:]))
        k -= m
    return replace(b, lignes=debut, fin=None), replace(b, lignes=suite, ou="", ref="", suite=True)


def _en_deux(n, d, fr, quoi, place, h):
    """Ce qui ne tient plus dans la colonne ``fr`` (``h`` de haut, pour ``place``), en deux : ce qu'on y pose, et la suite ; None : il passe
    entier à la colonne suivante. Un chapitre tient peut-être sans son dessin, qui le suit (``page.Figure.flottante``) ; sinon il se coupe
    entre deux lignes, s'il laissait vide plus que ``BLANC`` de la colonne — celle qui décide, ``BLANC_DECIDE``, ou si aucune colonne de la
    page ne la porte entière. Le tableau de toutes ne se coupe que dans ce dernier cas."""
    genre, haut = quoi[0], fr.y >= fr.top - 8
    entier = any(f.fits(h) for f in _apres(n, fr))
    if genre == "verifications":
        a, fin = quoi[1], len(n.P.recap.lignes)
        b = None if entier else next((b for b in range(fin - COUPE_MIN, a + COUPE_MIN - 1, -1) if n._hauteur(d, fr, (genre, a, b)) <= place), None)
        return b and [(genre, a, b), (genre, b)]
    if genre not in ("bloc", "gouvernante"):
        return None
    b, g = quoi[1:]
    fig = next((x for x in b.lignes if isinstance(x, Figure) and x.flottante), None)
    if fig is not None:
        seul = replace(b, lignes=[x for x in b.lignes if x is not fig])
        if n._hauteur(d, fr, (genre, seul, g)) <= place:
            return [(genre, seul, g), ("figure", fig, g, b)]
    if not (haut or place >= (BLANC if genre == "bloc" else BLANC_DECIDE) * (fr.top - fr.bottom) or genre == "gouvernante" and not entier):
        return None
    k, trop = 0, sum(map(_morceaux, b.lignes))
    while trop - k > 1:                                  # le plus de morceaux qui tiennent
        m = (k + trop) // 2
        k, trop = (m, trop) if n._hauteur(d, fr, (genre, _couper(b, m)[0], g)) <= place else (k, m)
    while k:
        debut, suite = _couper(b, k)
        x = debut.lignes[-1]
        if _compte(suite) >= COUPE_MIN and not (isinstance(x, Ligne) and x.pleine):      # (une phrase reste avec ce qu'elle annonce)
            return [(genre, debut, g), (genre, suite, g)] if _compte(debut) >= COUPE_MIN else None
        k -= 1
    return None


def donnees(n, d, fr, dessiner=True):
    """Le tableau des données : le libellé en gris, la valeur à côté, un filet entre deux lignes ; rend sa hauteur."""
    S, y0 = n.S, fr.y
    n._titre_section(d, fr, TITRE_DONNEES, dessiner)
    for lib, val in n.P.donnees:
        lignes = n._replier(d, val, S.f_b, S_DONNEES, fr.w - X_VALEUR, "données")
        for j, ln in enumerate(lignes):
            fr.down(LEAD_TAB)
            if dessiner:
                if not j:
                    d.t(fr.x, fr.y, lib, S.f_b, S_DONNEES, S.mut)
                d.t(fr.x + X_VALEUR, fr.y, ln, S.f_b, S_DONNEES, S.ink)
        fr.down(2.6)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.05), 0.35)
    fr.down(2)
    return y0 - fr.y


def _barre(n, d, x, y, w, h, b):
    """La barre du taux de ``b`` : pleine à 100 % ; au-delà, rouge, le trait de la limite dedans."""
    S, eta = n.S, max(0.0, b.eta)
    d.box(x, y, w, h, fill=mix(S.rule, "#FFFFFF", 0.25))
    large = max(1.0, eta) if eta != float("inf") else 1.0
    d.box(x, y, w * min(1.0, eta / large), h, fill=(S.ok if b.ok else S.ko) if b.verdict else mix(S.mut, "#FFFFFF", 0.45))
    if large > 1.0:
        d.line(x + w / large, y - 0.8, x + w / large, y + h + 0.8, "#FFFFFF", 0.9)


def _serre(n, d, fr):
    """Ce que chaque ligne du tableau rend : avec les espaces de la page (``NoteA3.air``), et de quoi tenir au-dessus de la conclusion."""
    cadre = n.disposition[0]["cadres"][-1]
    lignes = len(n.P.recap.lignes) + len(n.P.recap_fin)
    trop = (n._hauteur(d, fr, ("verifications", 0, None, 0.0)) - (cadre.top - cadre.bottom)) / lignes
    return min(SERRE, max(SERRE * (1 - n.air), trop))


def verifications(n, d, fr, a=0, b=None, serre=None, vide=0.0, dessiner=True):
    """« Vérifications » : une ligne par vérification (celles de ``Page.recap``, dans son ordre), sous le nom de leur groupe ; la
    première, celle qui décide, sur fond de sa couleur ; les lignes de fin du client (``Page.recap_fin`` : les pinces) ferment le tableau.
    Un minimum de détail (``Bloc.detail`` : la gorge ≥ 3 mm) n'a que son verdict.
    Trop long pour une colonne, même serré (quarante-quatre vérifications et six réserves d'un joint par éclisses), il CONTINUE dans la
    suivante : ses lignes ``a`` à ``b``, « Vérifications (suite) ».
    Il s'aère de la place que la suite laisse vide au bas de la colonne (``vide`` ; ``AERE`` au plus par ligne). Rend sa hauteur."""
    S, tab, y0 = n.S, n.P.recap, fr.y
    air, fin = -(_serre(n, d, fr) if serre is None else serre), b is None
    air += max(0.0, min(AERE, (vide - 1) / (len(tab.lignes) - a + len(n.P.recap_fin))))
    w_image, h_image = (x * (1 + min(0.0, air) / H_IMAGE) for x in (W_IMAGE, H_IMAGE))
    ou = {b.numero: (b, g.titre) for g in n.P.groupes for b in g.blocs}
    taux = len(tab.entetes) == 6                                     # (sans les taux : ni barre ni colonne du taux)
    n._titre_numerote(d, fr, None, TITRE_VERIFICATIONS + (SUITE if a else ""), dessiner)
    if dessiner and not a:
        d.t(fr.x1, fr.y + 4.2, ("la première décide ; " if qui_decide(n.P)[0] else "") + LECTURE, S.f_b, CHARTE.A3_REFERENCE, S.mut, "right")
        n.chapitres_imprimes.append((None, "verifications", n.pages, n._colonne))
    larg_v = max([d.w(c[-1], BOLD, S_TAB) for c in tab.lignes] + [14]) + 4
    x_v = fr.x1 - 3                                                  # le verdict, calé à droite
    x_t = x_v - larg_v - 2                                           # le taux
    x_b = x_t - 32 - W_BARRE if taux else x_v - larg_v               # la barre
    x_rd = x_b - 8                                                   # Rd, calé à droite
    w_rd = max([d.w(c[3], S.f_b, S_TAB) for c in tab.lignes] + [14])
    w_ed = max([d.w(c[2], S.f_b, S_TAB) for c in tab.lignes] + [14])
    x_ed = x_rd - w_rd - 11                                          # Ed, calé à droite contre « ≤ »
    x_q = fr.x + 19 + W_IMAGE + 8
    fr.down(LEAD_TAB - 1)
    if dessiner:
        for x, t, c in ((x_ed, tab.entetes[2], "right"), (x_rd, tab.entetes[3], "right")) + (((x_t, "taux", "right"),) if taux else ()):
            d.t(x, fr.y, t, BOLD, S_TAB - 0.6, S.mut, c)
    fr.down(1.5)
    groupe = None
    for c in tab.lignes[a:b]:
        b, g = ou[int(c[0])]
        if g and g != groupe and (not b.gouverne or len(n.P.groupes) == 1):
            groupe = g
            fr.down(LEAD_TAB + 1.5 * n.air)
            if dessiner:
                d.t(fr.x, fr.y, g, BOLD, S_TAB - 0.6, S.acc)
            fr.down(2.2)
            if dessiner:
                d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.35)
        lignes = n._replier(d, c[1], BOLD if b.gouverne else S.f_b, S_TAB, x_ed - w_ed - 8 - x_q, "vérifications")
        h = max(len(lignes) * LEAD_TAB + 3.4, H_IMAGE + 1.8) + air
        y = fr.y - h / 2 - S_TAB * 0.34                              # la ligne de base d'un texte centré dans la ligne
        if dessiner:
            col = (S.ok if b.ok else S.ko) if b.verdict else S.mut
            if b.gouverne:
                d.box(fr.x - 3, fr.y - h, fr.w + 6, h, fill=mix(col, "#FFFFFF", 0.88))
            d.t(fr.x, y, c[0], S.f_b, S_TAB, S.mut)
            image = IM.nature(b.titre, g)
            if image:
                IM.peindre(d, image, fr.x + 19, fr.y - h / 2 - h_image / 2, w_image, h_image)
            for j, ln in enumerate(lignes):
                d.t(x_q, y + (len(lignes) - 1) * LEAD_TAB / 2 - j * LEAD_TAB, ln, BOLD if b.gouverne else S.f_b, S_TAB, S.ink)
            d.t(x_ed, y, c[2], S.f_b, S_TAB, S.ink, "right")
            if c[2] and c[3]:
                d.t(x_ed + 5.5, y, "≤" if b.ok else ">", S.f_b, S_TAB, S.mut, "center")
            d.t(x_rd, y, c[3], S.f_b, S_TAB, S.ink, "right")
            if taux and b.eta is not None and not (b.detail and b.ok):
                _barre(n, d, x_b, fr.y - h / 2 - 2, W_BARRE, 4, b)
                d.t(x_t, y, c[4], BOLD if b.verdict else S.f_b, S_TAB, col, "right")
            d.t(x_v, y, c[-1], BOLD if b.verdict else S.f_b, S_TAB, col, "right")
        fr.down(h)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.05), 0.35)
    for txt, ok, *num in n.P.recap_fin if fin else ():
        v = "" if ok is None else verdict(ok)
        lignes = n._replier(d, txt, S.f_b, S_TAB, x_v - larg_v - x_q, "vérifications")
        h = max(len(lignes) * LEAD_TAB + 3.4, H_IMAGE + 1.8) + air
        y = fr.y - h / 2 - S_TAB * 0.34
        if dessiner:
            if ok is False:
                d.box(fr.x - 3, fr.y - h, fr.w + 6, h, fill=mix(S.ko, "#FFFFFF", 0.88))
            d.t(fr.x, y, str(num[0]) if num and num[0] else "", S.f_b, S_TAB, S.mut)
            image = IM.nature(txt)
            if image:
                IM.peindre(d, image, fr.x + 19, fr.y - h / 2 - h_image / 2, w_image, h_image)
            for j, ln in enumerate(lignes):
                d.t(x_q, y + (len(lignes) - 1) * LEAD_TAB / 2 - j * LEAD_TAB, ln, S.f_b, S_TAB, S.ink)
            d.t(x_v, y, v, BOLD, S_TAB, S.ok if ok else S.ko, "right")
        fr.down(h)
        if dessiner:
            d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.05), 0.35)
    fr.down(1 + 9 * n.air)
    return y0 - fr.y


def gouvernante(n, d, fr, b, groupe, dessiner=True):
    """Le chapitre de la vérification qui décide, en grand et encadré : son élément, son titre, son taux et sa barre ; son image et ce
    qui casse, à côté de « où » ; ses lignes de calcul, comme les autres chapitres. Rend sa hauteur."""
    S, y0 = n.S, fr.y
    col = S.ok if b.ok else S.ko
    taux, v = ("", "") if b.suite else (b.taux, verdict(b.ok, b.verdict, b.mot))
    fr.down(4 * n.air)
    if dessiner:                                                     # le cadre se pose sous le texte : sa hauteur d'abord
        h = n._hauteur(d, fr, ("gouvernante", b, groupe)) - 13 * n.air
        d.box(fr.x - 4, fr.y - h, fr.w + 8, h, fill=mix(col, "#FFFFFF", 0.965), stroke=mix(col, "#FFFFFF", 0.35), lw=0.9)
    n._cle = b.cle
    if not b.suite:
        fr.down(S_TAB + 3 + 2 * n.air)
        if dessiner:
            d.t(fr.x, fr.y, f"{DECIDE} · {groupe}" if groupe else DECIDE, BOLD, S_TAB, col)
    w_v = d.w(v, BOLD, S_DECIDE)
    w_t = d.w(taux, BOLD, S_DECIDE) + 10 if taux else 0
    titres = n._replier(d, b.titre + (SUITE if b.suite else ""), S.f_h, S_DECIDE - 1, fr.w - 19 - w_v - w_t - 10, "titre")
    fr.down(S_DECIDE + 2)
    if dessiner:
        d.t(fr.x, fr.y, str(b.numero), S.f_h, S_DECIDE - 1, S.acc)
        for i, ln in enumerate(titres):
            d.t(fr.x + 19, fr.y - i * (S_DECIDE + 1), ln, S.f_h, S_DECIDE - 1, S.acc)
        d.t(fr.x1, fr.y, v, BOLD, S_DECIDE, col, "right")
        if taux:
            d.t(fr.x1 - w_v - 10, fr.y, taux, BOLD, S_DECIDE, col, "right")
        if not b.suite:
            n.chapitres_imprimes.append((b.numero, b.cle, n.pages, n._colonne))
    fr.down((len(titres) - 1) * (S_DECIDE + 1) + 3 + 1.5 * n.air)
    if taux:
        fr.down(5)
        if dessiner:
            _barre(n, d, fr.x, fr.y, fr.w, 5, b)
    elif dessiner:
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(col, "#FFFFFF", 0.35), 0.6)
    fr.down(1 + 2 * n.air)
    # l'image et, à sa droite, ce qui casse, la référence et « où »
    image = None if b.suite else IM.nature(b.titre, groupe)
    grande = image and not isinstance(b.lignes[0] if b.lignes else None, Figure)     # (le client y dessine lui-même ce qui casse)
    w_g, h_g = (x * (0.5 + 0.5 * n.air) for x in GRANDE)
    x = fr.x + (w_g + 10 if grande else 0)
    y_h = fr.y
    textes = [(IM.IMAGES[image][1], BOLD, S_TAB + 0.3, S.ink, LEAD_TAB + 0.6)] if image else []
    textes += [(b.ou, S.f_b, S_TAB, S.mut, LEAD_TAB - 0.6)] if b.ou else []
    textes += [(b.ref, S.f_b, CHARTE.A3_REFERENCE, S.mut, LEAD_TAB - 0.6)] if b.ref else []
    for txt, police, taille, couleur, lead in textes:
        for ln in n._replier(d, txt, police, taille, fr.x1 - x, "ce qui décide"):
            fr.down(lead)
            if dessiner:
                d.t(x, fr.y, ln, police, taille, couleur)
    if grande:
        fr.down(max(0.0, h_g + 2 - (y_h - fr.y)))
        if dessiner:
            IM.peindre(d, image, fr.x, y_h - h_g - 1, w_g, h_g)
    fr.down(1 + 2 * n.air)
    n._corps(d, fr, b, dessiner)
    fr.down(5 + 9 * n.air)
    n._cle = None
    return y0 - fr.y


PAS_COLONNE = 8.0                    # le pas de la recherche de la hauteur commune (pt)


def equilibrer(n, d, frames, file, dit):
    """La dernière page de suite (02/01/2027 : « une page 2 aux deux tiers vide ») : quand ce qui reste (``file``) y tient sans rien couper,
    ses colonnes prennent toutes la même hauteur, la plus courte qui le porte — au lieu d'une colonne pleine et de deux vides. ``dit`` : le
    dernier groupe nommé. Rend vrai quand elles l'ont prise."""
    mesures, h_groupe = _mesures(n, d, frames[0], file), n._hauteur(d, frames[0], ("groupe", ""))
    place = next((p for p in (PAS_COLONNE * i for i in range(1, int(frames[0].room() / PAS_COLONNE) + 1))
                  if _ranges(h_groupe, mesures, [p] * len(frames), dit, True) == len(file)), None)
    for fr in frames if place else ():
        fr.bottom = fr.top - place - 2
        x, _y, w, _h = fr.boite
        fr.boite = (x, fr.bottom - 4, w, fr.top + 3 - fr.bottom + 4)
    return place is not None
