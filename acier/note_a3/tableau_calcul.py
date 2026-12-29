# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — le TABLEAU DE CALCUL (une responsabilité : dessiner, dans sa colonne, un
``page.TableauCalcul``).

Décision du propriétaire du 13/12/2026 (NA5, les cornières : « deux tableaux distincts … section 1, 2, 3, 4 qui se
mettent correctement … les bras de levier, les moments, les W, tout ça, mais en un seul ») : une LIGNE par coupe, une
COLONNE par grandeur, la FORMULE de la grandeur dans son en-tête. L'en-tête d'une colonne a trois bandes alignées
d'une colonne à l'autre — le symbole (« M = », gras), la formule (« R·(bras + Δx) », repliée quand le tableau ne
tiendrait pas, à une espace que la règle des coupures permet : ``_couper``), l'unité (« kN·m », en gris) — ; les cases
sont des nombres alignés à droite ; la colonne
du taux (une décimale, la règle de l'écran) puis celle du verdict (OK / NON OK, « hors verdict » en gris) ferment la
ligne. Rien n'est calculé ici : chaque texte arrive composé. Une case plus large que sa colonne, un tableau plus large
que la sienne sont relevés (``warnings`` de la mise en page), jamais tronqués.

Ce qui a été imprimé est relevé pour les tests : ``tableaux_imprimes`` (la clé du chapitre et le tableau)."""
from ndc_pdf import coupures as CP
from ndc_pdf import releve_textes as RT
from ndc_pdf.kit import mix
from ndc_pdf import charte as CHARTE
from acier.note_a3.sans_taux import verdict

BOLD = CHARTE.GRAS
S_CASE, LEAD_CASE = 7.3, 9.6         # les cases (la taille des petits tableaux du kit)
S_ENTETE, LEAD_ENTETE = 6.7, 8.1     # les en-têtes
ECART = 6.0                          # l'écart minimal entre deux colonnes


def _couper(texte):
    """Les découpes possibles d'une formule en deux lignes, aux seules espaces que LA règle des coupures permet
    (``ndc_pdf.coupures``, convention ``FIN`` des notes A3 : × + − finissent la ligne ; lot DH, étape 3) : [(début, fin),
    …]."""
    return CP.coupures_permises(texte, CP.FIN)


class _Colonne:
    """Une colonne mesurée : ses trois bandes d'en-tête, ses cases, sa largeur, son alignement."""

    def __init__(self, d, regulier, symbole, formule, unite, cases, droite=True, police=None):
        self.symbole, self.unite, self.cases, self.droite = symbole, unite, cases, droite
        self.formule = [formule] if formule else []
        self.regulier = regulier
        self.police = police or regulier
        self.d = d
        self.largeur = self.naturelle()

    def naturelle(self):
        d = self.d
        w = [d.w(self.symbole, BOLD, S_ENTETE), d.w(self.unite, self.regulier, S_ENTETE)]
        w += [d.w(ln, self.regulier, S_ENTETE) for ln in self.formule]
        w += [d.w(c, self.police, S_CASE) for c in self.cases]
        return max(w)

    def replier(self):
        """La formule repliée en deux lignes à l'espace qui rend la colonne la plus étroite ; False : rien à gagner."""
        if len(self.formule) != 1:
            return False
        avant = self.largeur
        meilleure = None
        for a, b in _couper(self.formule[0]):
            self.formule = [a, b]
            w = self.naturelle()
            if w < avant - 0.5 and (meilleure is None or w < meilleure[0]):
                meilleure = (w, [a, b])
            self.formule = [a + " " + b]
        if meilleure is None:
            return False
        self.largeur, self.formule = meilleure
        return True


def dessiner(note, d, fr, tab, dessiner=True):
    """Le tableau ``tab`` dans la colonne ``fr`` de la mise en page ``note`` (``mise_en_page.NoteA3`` : son style, ses
    relevés) ; ``dessiner`` faux : la mesure seule. Rend la hauteur prise."""
    S = note.S
    y0 = fr.y
    reg = S.f_b
    cols = [_Colonne(d, reg, tab.entete, "", "", [r.etiquette for r in tab.rangees], droite=False, police=BOLD)]
    for i, c in enumerate(tab.colonnes):
        cols.append(_Colonne(d, reg, c.symbole + (" =" if c.formule else ""), c.formule, c.unite,
                             [r.cellules[i] for r in tab.rangees]))
    if tab.taux:
        sym, _sep, formule = tab.taux.partition(" = ")
        cols.append(_Colonne(d, reg, sym + " =", formule, "", [r.taux for r in tab.rangees], police=BOLD))
    cols.append(_Colonne(d, reg, "", "", "", [verdict(r.ok, r.verdict, r.mot) if r.ok is not None else ""
                                             for r in tab.rangees], police=BOLD))
    # le tableau tient-il ? sinon, les formules se replient (la plus large d'abord)
    def total():
        return sum(c.largeur for c in cols) + ECART * (len(cols) - 1)
    while total() > fr.w:
        candidates = sorted((c for c in cols if len(c.formule) == 1), key=lambda c: -c.largeur)
        if not any(c.replier() for c in candidates[:1]) and not any(c.replier() for c in candidates[1:]):
            break
    if total() > fr.w + 0.5 and dessiner:
        note.warnings.append(f"tableau de calcul : {total() - fr.w:.0f} pt de trop pour sa colonne")
    # l'espace restant entre les colonnes, à parts égales
    jeu = max(ECART, (fr.w - sum(c.largeur for c in cols)) / max(1, len(cols) - 1))
    xs, x = [], fr.x
    for c in cols:
        xs.append(x)
        x += c.largeur + jeu
    n_formule = max([len(c.formule) for c in cols] + [0])
    a_unite = any(c.unite for c in cols)
    # --- l'en-tête : symbole, formule, unité, chacun sur sa bande
    bandes = 1 + n_formule + (1 if a_unite else 0)
    fr.down(LEAD_ENTETE)
    if dessiner:
        for c, x in zip(cols, xs):
            ax, xx = ("right", x + c.largeur) if c.droite else ("left", x)
            if RT.ACTIF is not None and len(c.formule) > 1:     # le relevé des gardes des notes : la formule repliée
                RT.ACTIF.repli("tableau", c.formule, reg, S_ENTETE, c.largeur)
            d.t(xx, fr.y, c.symbole, BOLD, S_ENTETE, S.mut, ax)
            for j, ln in enumerate(c.formule):
                d.t(xx, fr.y - (j + 1) * LEAD_ENTETE, ln, reg, S_ENTETE, S.mut, ax)
            if c.unite:
                d.t(xx, fr.y - (bandes - 1) * LEAD_ENTETE, c.unite, reg, S_ENTETE, mix(S.mut, "#FFFFFF", 0.25), ax)
    fr.down((bandes - 1) * LEAD_ENTETE + 2.6)
    if dessiner:
        d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.45)
    # --- les lignes : l'étiquette, les cases, le taux et le verdict (couleur du verdict ; gris : une information)
    for k, r in enumerate(tab.rangees):
        fr.down(LEAD_CASE)
        if dessiner:
            col = (S.ok if r.ok else S.ko) if (r.ok is not None and r.verdict) else S.mut
            for i, (c, x) in enumerate(zip(cols, xs)):
                txt = c.cases[k]
                if not txt:
                    continue
                if d.w(txt, c.police, S_CASE) > c.largeur + 0.5:
                    note.warnings.append(f"tableau de calcul : « {txt} » dépasse sa colonne")
                if i == 0:
                    d.t(x, fr.y, txt, BOLD, S_CASE, S.acc if r.gouverne else S.ink)
                elif i >= len(cols) - (2 if tab.taux else 1):
                    d.t(x + c.largeur, fr.y, txt, BOLD, S_CASE, col, "right")
                else:
                    d.t(x + c.largeur, fr.y, txt, reg, S_CASE, S.ink if r.verdict else S.mut, "right")
        fr.down(2.2)
        if dessiner:
            d.line(fr.x, fr.y + 0.6, fr.x1, fr.y + 0.6, mix(S.rule, S.ink, 0.05), 0.35)
    fr.down(2)
    if dessiner:
        note.tableaux_imprimes.append((note._cle, tab))
    return y0 - fr.y
