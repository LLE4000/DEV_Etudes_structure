# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la PREMIÈRE PAGE QUI SUFFIT (une responsabilité : ce que ``page.Page.synthese`` ajoute à la
mise en page, pour les notes qui la demandent).

Décision du propriétaire du 02/01/2027 (« améliore un peu les 3 moins bonnes notes : soudure, choix de profil et assemblage »,
sur l'avis du même jour et son plan commun) : on lit la note dans l'ordre, et la première page suffit —

1. les DONNÉES en tableau (``donnees`` : libellé, valeur), sous le dessin, dans la colonne grise ;
2. les premiers chapitres du client (les charges, les limites) ;
3. CELLE QUI DÉCIDE en grand, encadrée (``gouvernante``) : son image, ce qui casse, ses formules ;
4. « Vérifications » (``verifications``) : toutes les vérifications d'un coup d'œil, une ligne chacune — sa petite image
   (``images``), ce qui agit ≤ ce qui résiste, sa barre et son taux, le numéro du chapitre qui la détaille —, celle qui décide en
   tête ;
5. la CONCLUSION, au bas de la dernière colonne de la page 1 (``mise_en_page.NoteA3._conclure``).

Le détail des autres vérifications suit, dans l'ordre du tableau : sur la page 1 quand tout y tient, sinon à part, sur les pages de suite
(``NoteA3.a_part``) — ou à la suite du tableau quand ces pages n'y suffiraient pas (``mise_en_page.ranger``, règle 4). Rien n'est
recalculé ni retiré ; sans les taux, ni barre ni pourcentage. Une note qui ne demande pas ``synthese`` est inchangée."""
from ndc_pdf.kit import mix
from ndc_pdf import charte as CHARTE
from acier.note_a3 import images as IM
from acier.note_a3.page import Figure
from acier.note_a3.sans_taux import verdict

S_TAB, LEAD_TAB = CHARTE.A3_TABLEAU, 9.6
S_DECIDE = 1.3 * CHARTE.A3_TITRE     # le taux de la vérification qui décide (son titre, un point de moins)
S_DONNEES = CHARTE.ASM_DONNEES       # le tableau des données : la taille des textes de la colonne grise
BOLD = CHARTE.GRAS
TITRE_DONNEES, TITRE_VERIFICATIONS, TITRE_CONCLUSION = "Données", "Vérifications", "Conclusion"
LECTURE = "le numéro est celui de son chapitre"
DECIDE = "Ce qui décide"
X_VALEUR = 88                        # la colonne des valeurs du tableau des données
W_IMAGE, H_IMAGE, W_BARRE = 17.0, 11.4, 44.0      # une ligne du tableau : son image, sa barre
AERE, SERRE = 5.0, 2.6               # ce que chaque ligne du tableau gagne au plus quand la colonne garde de la place, ou rend au plus
AERE_A_PART = 8.0                    # (le détail à part : toute la colonne est au tableau et à la conclusion)
GRANDE = (78.0, 52.0)                # l'image de la vérification qui décide (plus petite quand la page se resserre)


def qui_decide(P):
    """(le chapitre de la vérification qui décide, le titre de son groupe) ; (None, "") quand rien ne décide."""
    return next(((b, g.titre) for g in P.groupes for b in g.blocs if b.gouverne), (None, ""))


def flux(n):
    """Ce que la page range, dans l'ordre : les premiers chapitres, les hypothèses que la colonne grise n'a pas gardées, la vérification
    qui décide, le tableau de toutes, puis le détail des autres par groupe ; ``NoteA3.a_part`` : le tableau en tête de la colonne
    suivante (« colonne »), le détail sur la page suivante (« page »)."""
    P, (b_, g_) = n.P, qui_decide(n.P)
    F = [("bloc", b, None) for b in P.chapitres]
    if P.hypotheses and not n.hypotheses_en_colonne:
        F.append(("hypotheses",))
    if b_ is not None:
        F.append(("gouvernante", b_, g_))
    if P.recap.lignes:
        F += [("colonne",), ("verifications", 0), ("page",)] if n.a_part else [("verifications", 0)]
    for g in P.groupes:
        reste = [b for b in g.blocs if b is not b_]
        F += ([("groupe", g.titre)] if reste else []) + [("bloc", b, g.titre) for b in reste]
    return F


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


def verifications(n, d, fr, a=0, b=None, serre=None, dessiner=True):
    """« Vérifications » : une ligne par vérification (celles de ``Page.recap``, dans son ordre), sous le nom de leur groupe ; la
    première, celle qui décide, sur fond de sa couleur ; les lignes de fin du client (``Page.recap_fin`` : les pinces) ferment le tableau.
    Un minimum de détail (``Bloc.detail`` : la gorge ≥ 3 mm) n'a que son verdict.
    Trop long pour une colonne, même serré (quarante-quatre vérifications et six réserves d'un joint par éclisses), il CONTINUE dans la
    suivante : ses lignes ``a`` à ``b``, « Vérifications (suite) ».
    Dessiné, il s'aère de la place que la suite laisserait vide au bas de la colonne (``AERE``). Rend sa hauteur."""
    S, tab, y0 = n.S, n.P.recap, fr.y
    air, fin = -(_serre(n, d, fr) if serre is None else serre), b is None
    if dessiner and fin:
        reste = fr.room() - n._hauteur(d, fr, ("verifications", a))
        F = flux(n)
        suite = F[F.index(("verifications", 0)) + 1:][:2]           # (un titre et son chapitre)
        if n.a_part or sum(n._hauteur(d, fr, q) for q in suite) > reste:
            air += max(0.0, min(AERE_A_PART if n.a_part else AERE, (reste - 1) / (len(tab.lignes) - a + len(n.P.recap_fin))))
    w_image, h_image = (x * (1 + (min(0.0, air) + max(0.0, air - AERE)) / H_IMAGE) for x in (W_IMAGE, H_IMAGE))
    ou = {b.numero: (b, g.titre) for g in n.P.groupes for b in g.blocs}
    taux = len(tab.entetes) == 6                                     # (sans les taux : ni barre ni colonne du taux)
    num = n.P.num_recap
    n._titre_numerote(d, fr, num, TITRE_VERIFICATIONS + (" (suite)" if a else ""), dessiner)
    if dessiner and not a:
        d.t(fr.x1, fr.y + 4.2, ("la première décide ; " if qui_decide(n.P)[0] else "") + LECTURE, S.f_b, CHARTE.A3_REFERENCE, S.mut, "right")
        n.chapitres_imprimes.append((num, "verifications", n.pages, n._colonne))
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
    fr.down(4 * n.air)
    if dessiner:                                                     # le cadre se pose sous le texte : sa hauteur d'abord
        h = n._hauteur(d, fr, ("gouvernante", b, groupe)) - 13 * n.air
        d.box(fr.x - 4, fr.y - h, fr.w + 8, h, fill=mix(col, "#FFFFFF", 0.965), stroke=mix(col, "#FFFFFF", 0.35), lw=0.9)
    n._cle = b.cle
    fr.down(S_TAB + 3 + 2 * n.air)
    if dessiner:
        d.t(fr.x, fr.y, f"{DECIDE} · {groupe}" if groupe else DECIDE, BOLD, S_TAB, col)
    v = verdict(b.ok, b.verdict, b.mot)
    w_v = d.w(v, BOLD, S_DECIDE)
    w_t = d.w(b.taux, BOLD, S_DECIDE) + 10 if b.taux else 0
    titres = n._replier(d, b.titre, S.f_h, S_DECIDE - 1, fr.w - 19 - w_v - w_t - 10, "titre")
    fr.down(S_DECIDE + 2)
    if dessiner:
        d.t(fr.x, fr.y, str(b.numero), S.f_h, S_DECIDE - 1, S.acc)
        for i, ln in enumerate(titres):
            d.t(fr.x + 19, fr.y - i * (S_DECIDE + 1), ln, S.f_h, S_DECIDE - 1, S.acc)
        d.t(fr.x1, fr.y, v, BOLD, S_DECIDE, col, "right")
        if b.taux:
            d.t(fr.x1 - w_v - 10, fr.y, b.taux, BOLD, S_DECIDE, col, "right")
        n.chapitres_imprimes.append((b.numero, b.cle, n.pages, n._colonne))
    fr.down((len(titres) - 1) * (S_DECIDE + 1) + 3 + 1.5 * n.air)
    if b.taux:
        fr.down(5)
        if dessiner:
            _barre(n, d, fr.x, fr.y, fr.w, 5, b)
    elif dessiner:
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(col, "#FFFFFF", 0.35), 0.6)
    fr.down(1 + 2 * n.air)
    # l'image et, à sa droite, ce qui casse, la référence et « où »
    image = IM.nature(b.titre, groupe)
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


def equilibrer(n, d, frames, reste):
    """La dernière page de suite (02/01/2027 : « une page 2 aux deux tiers vide ») : quand ce qui ``reste`` y tient, ses colonnes prennent
    toutes la même hauteur, la plus courte qui le porte — au lieu d'une colonne pleine et de deux vides."""
    hauteurs, attache = [], 0.0                                      # (la hauteur, ce qu'elle gagne en tête d'une colonne)
    for quoi in reste:
        h = n._hauteur(d, frames[0], quoi)
        if quoi[0] == "groupe":                                      # (un titre de groupe reste avec son premier chapitre)
            attache = h
            continue
        rappel = not attache and len(quoi) > 2 and quoi[2]           # en tête, un chapitre rappelle son groupe : « … (suite) »
        hauteurs.append((attache + h, n._hauteur(d, frames[0], ("groupe", rappel)) if rappel else 0.0))
        attache = 0.0

    def tient(place):
        k, y = 0, 0.0
        for h, rappel in hauteurs:
            if y and y + h > place:
                k, y = k + 1, 0.0
            y += h + (0.0 if y else rappel)
            if y > place or k >= len(frames):
                return False
        return True
    plein = frames[0].room()
    place = next((p for p in (PAS_COLONNE * i for i in range(1, int(plein / PAS_COLONNE) + 1)) if tient(p)), None)
    if place is None:
        return
    for fr in frames:
        fr.bottom = fr.top - place - 2
        x, _y, w, _h = fr.boite
        fr.boite = (x, fr.bottom - 4, w, fr.top + 3 - fr.bottom + 4)
