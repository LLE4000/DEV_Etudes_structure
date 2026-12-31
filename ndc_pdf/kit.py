r"""
kit.py — briques de mise en page.

Une Frame est une colonne rectangulaire avec son propre curseur vertical :
c'est ce qui permet des architectures très différentes (une colonne, deux
colonnes, rail latéral, paysage) sans dupliquer la logique de contenu.
"""
import io

from reportlab.pdfgen import canvas as _canvas
from reportlab.lib.colors import HexColor, Color

from .fonts import register_all, draw_text, string_width
from . import coupures as CP
from . import releve_textes as RT
from . import mathx as M
from . import charte as CHARTE


def hx(v):
    return HexColor(v) if isinstance(v, str) else v


def mix(a, b, t):
    a, b = hx(a), hx(b)
    return Color(a.red + (b.red - a.red) * t,
                 a.green + (b.green - a.green) * t,
                 a.blue + (b.blue - a.blue) * t)


class Frame:
    """Colonne de composition : x, largeur, haut et bas, curseur y."""

    def __init__(self, x, top, w, bottom):
        self.x, self.top, self.w, self.bottom = x, top, w, bottom
        self.y = top
        self.min_y = top
        self.encre = (None, [])         # (y, profil d'encre) de la dernière ligne riche posée (``riche.descendre``)

    @property
    def x1(self):
        return self.x + self.w

    def room(self):
        return self.y - self.bottom

    def fits(self, h):
        return self.y - h >= self.bottom

    def down(self, h):
        self.y -= h
        if self.y < self.min_y:
            self.min_y = self.y
        return self.y

    def overflow(self):
        return max(0.0, self.bottom - self.min_y)


class Doc:
    def __init__(self, path, page, title="Note de calcul", author=""):
        """``path`` : le fichier à écrire ; None : le document reste en mémoire (``octets`` le rend)."""
        register_all()
        self.tampon = io.BytesIO() if path is None else None
        self.c = _canvas.Canvas(path if self.tampon is None else self.tampon, pagesize=page)
        self.c.setTitle(title)
        if author:
            self.c.setAuthor(author)
        self.W, self.H = page
        self.n = 0

    # --------------------------------------------------------- primitives
    def t(self, x, y, s, f, size, col, align="left", track=0.0):
        return draw_text(self.c, x, y, s, f, size, hx(col), align, charspace=track)

    def w(self, s, f, size):
        return string_width(s, f, size)

    def corps(self, s, f, size, place, mini=6.0):
        """Le corps qui fait tenir ``s`` sur sa ``place`` : ``size``, réduit au besoin, jamais sous ``mini``."""
        w = self.w(s, f, size)
        return max(mini, size * place / w) if w > place > 0 else size

    def line(self, x1, y1, x2, y2, col, lw=0.5, dash=None):
        self.c.setStrokeColor(hx(col))
        self.c.setLineWidth(lw)
        if dash:
            self.c.setDash(*dash)
        self.c.line(x1, y1, x2, y2)
        if dash:
            self.c.setDash()

    def box(self, x, y, w, h, fill=None, stroke=None, lw=0.5, r=0):
        c = self.c
        if fill is not None:
            c.setFillColor(hx(fill))
        if stroke is not None:
            c.setStrokeColor(hx(stroke))
            c.setLineWidth(lw)
        if r:
            c.roundRect(x, y, w, h, r, stroke=1 if stroke else 0,
                        fill=1 if fill else 0)
        else:
            c.rect(x, y, w, h, stroke=1 if stroke else 0, fill=1 if fill else 0)

    def wrap(self, s, f, size, width):
        """Les lignes de ``s`` repliées dans ``width`` : aux seules espaces ordinaires (une insécable, U+00A0, lie) que
        LA règle des coupures permet (``ndc_pdf.coupures``, convention ``FIN`` : × + − finissent la ligne), glouton
        comme avant ; un groupe insécable plus large que la ligne passe par le repli de secours de la règle (lot DH,
        étape 3 : il remplace ``acier/note_a3/mise_en_page._replier_fin``). Un texte sans coupure interdite se replie
        exactement comme avant."""
        lines = CP.lignes_texte(s, lambda t: string_width(t, f, size) <= width, CP.FIN)
        if RT.ACTIF is not None:                 # le relevé des gardes des notes (éteint : rien)
            RT.ACTIF.repli("wrap", lines, f, size, width)
        return lines

    def para(self, fr, s, f, size, col, lead=1.32, indent=0):
        for ln in self.wrap(s, f, size, fr.w - indent):
            fr.down(size * lead)
            self.t(fr.x + indent, fr.y, ln, f, size, col)
        return fr.y

    def fit(self, s, f, size, wmax, libre=False):
        """``s`` tronqué par « … » pour tenir dans ``wmax`` (``fit`` du module) ; ``libre`` : un champ libre
        d'identification, déclaré par le cartouche qui le pose."""
        return fit(s, f, size, wmax, libre=libre)

    def new_page(self, size=None, chrome=None):
        """Nouvelle page. `size` permet de mélanger portrait et paysage."""
        if self.n:
            self.c.showPage()
        self.n += 1
        if size is not None:
            self.c.setPageSize(size)
            self.W, self.H = size
        if chrome:
            chrome(self)

    def save(self):
        self.c.save()
        return self.n

    def octets(self):
        """Le document en mémoire, enregistré : ses octets."""
        self.save()
        return self.tampon.getvalue()


def fit(s, f, size, wmax, mot=False, libre=False):
    """``s`` tronqué par « … » pour tenir dans ``wmax`` — ``mot`` : coupé à un mot entier, jamais en plein mot. RÉSERVÉ à
    l'exception nommée (lot DH, étape 3, décisions D6 et D7 du 17/12/2026) : un champ LIBRE d'identification (projet,
    partie, chantier, nom du cas) abrégé dans un cartouche, écrit en entier sur la page 1. Un texte que le site compose
    lui-même ne prend jamais « … » : il se replie (``Doc.wrap``, LA règle des coupures). Chaque troncature est relevée
    (les gardes des notes la jugent), avec sa nature : ``libre`` — le cartouche DÉCLARE ses champs libres (constat de
    relecture du 18/12/2026) ; un texte tronqué sans cette déclaration est toujours une faute. Chaque appel est recensé par
    le cliquet de ``tests/test_troncatures.py`` (une liste qui ne fait que rétrécir)."""
    if string_width(s, f, size) <= wmax:
        return s
    complet = s
    while s and string_width(s + "…", f, size) > wmax:
        s = s[:-1]
    if mot and s and complet[len(s):len(s) + 1] not in ("", " ") and " " in s:
        s = s[:s.rindex(" ")]                    # (le mot coupé part en entier)
    if mot:
        s = s.rstrip(" ·;,—")
    if RT.ACTIF is not None:
        RT.ACTIF.tronque("fit", complet, s + "…", f, size, wmax, libre=libre)
    return s + "…"


# ------------------------------------------------------------------ blocs

def sym(d, x, y, s, ms, size, align="left"):
    """Dessine un symbole mathématique isolé."""
    if not s:
        return 0
    n = M.parse(s)
    w = M.width(n, ms, size)
    if align == "right":
        x -= w
    M.draw(d.c, n, x, y, ms, size)
    return w


def formula(d, fr, label, expr, ms, size, col_lab, f_lab, s_lab,
            lead=1.0, indent=0, label_mode="above", label_w=0.34, tag=None,
            min_size=6.0):
    """
    Compose une formule dans la colonne. label_mode :
    above (libellé au-dessus), left (libellé en colonne), none.
    Réduit la taille si la formule dépasse la largeur disponible.
    """
    node = M.parse(expr)
    xm = fr.x + indent
    avail = fr.w - indent
    if label_mode == "left":
        xm = fr.x + fr.w * label_w
        avail = fr.x1 - xm
    b = M.measure(node, ms, size)
    if b.w > avail:
        size = max(min_size, size * avail / b.w)
        b = M.measure(node, ms, size)
    gap_lab = 0.0
    if label and label_mode == "above":
        fr.down(s_lab * 1.25)
        d.t(fr.x + indent, fr.y, label, f_lab, s_lab, col_lab)
        gap_lab = s_lab * 0.45          # descendantes du libellé + respiration
    fr.down(b.a + 2 * lead + gap_lab)
    if label and label_mode == "left":
        d.t(fr.x, fr.y, d.fit(label, f_lab, s_lab, fr.w * label_w - 8),
            f_lab, s_lab, col_lab)
    M.draw(d.c, node, xm, fr.y, ms, size)
    if tag:
        d.t(fr.x1, fr.y, tag, f_lab, s_lab, col_lab, "right")
    fr.down(b.d + 3 * lead)
    return fr.y


ECART_SERRE = 5.0       # (pt) un libellé sans symbole et sa valeur au plus près, sans points de conduite


def _kv_place(d, fr, row, ms, f_lab, f_val, size, sym_col):
    """La disposition d'une ligne « libellé · symbole · valeur » : (valeur écrite, sa largeur, largeur du symbole, x du
    symbole, les lignes du libellé posées AU-DESSUS quand il ne tient pas devant ce qui le suit — [] : il tient)."""
    lab, sy, val, unit = row
    v = f"{val} {unit}".strip()
    wv = d.w(v, f_val, size)
    sw = M.width(M.parse(sy), ms, size) if sy else 0.0
    # le symbole recule si la valeur, calée à droite, viendrait le toucher
    xs = min(fr.x + fr.w * sym_col, fr.x1 - wv - sw - 8)
    xs = max(xs, fr.x)
    dessus = []
    # le libellé s'arrête où commence ce qui le suit : son symbole (à 6 pt), ou, sans symbole, sa valeur — au plus près
    # (``ECART_SERRE``), les points de conduite s'effaçant
    fin = xs - 6 if sy else fr.x1 - wv - ECART_SERRE
    if lab and d.w(lab, f_lab, size) > fin - fr.x:
        # (lot DH, étape 3) le libellé ne se tronque plus (« Poids propre » devenait « … ») : il passe sur sa propre ligne,
        # replié dans toute la largeur ; le symbole et la valeur suivent, sur la ligne d'après
        dessus = d.wrap(lab, f_lab, size, fr.w)
    return v, wv, sw, xs, dessus


def kv_lignes(d, fr, rows, ms, f_lab, f_val, size, sym_col=0.52):
    """Le nombre de lignes que ``kv_rows`` pose pour ``rows`` (une par ligne, plus celles d'un libellé posé au-dessus) :
    ce que l'appelant réserve avant de les poser."""
    return sum(1 + len(_kv_place(d, fr, r, ms, f_lab, f_val, size, sym_col)[4]) for r in rows)


def kv_rows(d, fr, rows, ms, f_lab, f_val, size, col_ink, col_mut, col_rule,
            mode="dots", sym_col=0.52, lead=1.55):
    """mode : dots (points de conduite) | flat | band. Un libellé qui ne tient pas devant son symbole et sa valeur passe
    sur sa propre ligne, au-dessus (jamais tronqué : lot DH, étape 3, décision D7 du 17/12/2026)."""
    for i, row in enumerate(rows):
        lab, sy = row[0], row[1]
        v, wv, sw, xs, dessus = _kv_place(d, fr, row, ms, f_lab, f_val, size, sym_col)
        for ln in dessus:
            fr.down(size * lead)
            d.t(fr.x, fr.y, ln, f_lab, size, col_ink)
        fr.down(size * lead)
        y = fr.y
        if mode == "band" and i % 2 == 0:
            d.box(fr.x - 3, y - size * 0.42, fr.w + 6, size * lead * 0.98,
                  fill=col_rule)
        if lab and not dessus:
            d.t(fr.x, y, lab, f_lab, size, col_ink)
        sym(d, xs, y, sy, ms, size)
        d.t(fr.x1, y, v, f_val, size, col_ink, "right")
        if mode == "dots":
            x0 = fr.x + (d.w(lab, f_lab, size) + 5 if lab and not dessus else 0)
            x1 = xs - 5
            if not dessus and x1 > x0 + 6:
                d.line(x0, y + 1.6, x1, y + 1.6, col_rule, 0.35, (0.5, 2.0))
            # (sans symbole, un libellé posé au-delà de la colonne des symboles : les points partent après lui)
            x0b = xs + (sw + 5 if sy else 0) if sy or dessus else max(xs, x0)
            x1b = fr.x1 - wv - 5
            if x1b > x0b + 6:
                d.line(x0b, y + 1.6, x1b, y + 1.6, col_rule, 0.35, (0.5, 2.0))
    return fr.y


ECART_COL = 7.0                # pt entre un nombre calé à droite et le texte de la colonne suivante


def ecart_col(plis):
    """L'écart d'une colonne à gauche qui suit un nombre : ECART_COL, ou moins s'il coupait un texte de plus. ``plis(e)`` :
    les lignes de chaque texte de la colonne quand elle cède ``e`` points (31/12/2026 : « NON OK » se lisait sur deux lignes)."""
    avant = plis(0.0)
    return next(e for e in (ECART_COL, 0.7 * ECART_COL, 0.4 * ECART_COL, 0.0) if plis(e) == avant)


def table(d, fr, cols, lignes, S, s_tab, lead, s_ent=5.6, ms=None, note=None, barre=None):
    """Un tableau dans la colonne : ``cols`` = (en-tête, largeur, alignement « left » | « right ») ; ``lignes`` = des
    cellules ``(style, texte[, …])`` — « lab » (replié dans sa colonne ; gras si cell[2]), « ref » (petit, gris,
    replié), « num » (à droite ; gras si cell[2]), « eta » (à droite, couleur du verdict cell[2] ; gras si cell[3] ;
    une barre de taux cell[4] quand ``barre(d, x, y, w, taux, couleur)`` est donné). ``S`` : le style (polices f_b,
    couleurs ink, mut, acc, rule, ok, ko). ``ms`` : une fonction couleur → MathStyle — alors les en-têtes et les textes
    « lab » et « ref » sont RICHES (ndc_pdf.riche : W_el,y composé) ; sans elle, du texte brut. ``note`` : une remarque
    grise sous le tableau (repliée sur trois lignes au plus si riche, sinon une ligne tronquée). Le titre du tableau
    est à l'appelant (chaque note a le sien). ``S.filet_tab`` (1,5 pt par défaut) : le filet d'une ligne au-dessus du haut de
    la suivante. Une cellule « lab » ou « num » dont cell[3] est vrai est RETENUE : un fond la marque. Une colonne à gauche
    qui suit une colonne à droite s'en écarte (``ecart_col`` ; « 0,44 2.a » se lisait d'un trait). Rend fr.y.

    Une seule source pour les notes garde-corps et soudures, qui portaient chacune leur copie (R2), et pour les fiches
    de la bibliothèque (styles.Style.justifications)."""
    from . import riche as RI
    st, filet = s_tab, getattr(S, "filet_tab", 1.5)

    def plier(cell, w):
        """(les lignes d'une cellule « lab » ou « ref », sa police, son corps, son encre)"""
        size, col = (st, S.ink) if cell[0] == "lab" else (st * 0.87, S.mut)
        f = CHARTE.GRAS if (cell[0] == "lab" and len(cell) > 2 and cell[2]) else S.f_b
        return RI.envelopper(cell[1], f, size, ms(col), w - 4) if ms else d.wrap(cell[1], S.f_b, size, w - 4), f, size, col

    xs, x, cols = [], fr.x, list(cols)
    for i, (ent, w, al) in enumerate(cols):
        if i and al == "left" and cols[i - 1][2] == "right":
            textes = [c[i] for c in lignes if len(c) > i and c[i][0] in ("lab", "ref")]
            e = ecart_col(lambda e: [len(plier(c, w - e)[0]) for c in textes])
            x, w = x + e, w - e
            cols[i] = (ent, w, al)
        xs.append(x)
        xe = x + (w - 3 if al == "right" else 0)
        if ms:
            RI.texte(d, xe, fr.y, ent, S.f_b, s_ent, S.mut, ms(S.mut), al)
        else:
            d.t(xe, fr.y, ent, S.f_b, s_ent, S.mut, al)
        x += w
    fr.down(2.5)
    d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.5)
    for cells in lignes:
        rendus, n_max = [], 1
        for (ent, w, al), cell in zip(cols, cells):
            style = cell[0]
            if style in ("lab", "ref"):
                ls, f, size, col = plier(cell, w)
                n_max = max(n_max, len(ls))
                rendus.append((style, ls, cell, f, size, col))
            else:
                rendus.append((style, [cell[1]], cell, S.f_b, st, S.ink))
        h = lead * n_max + 1.2
        fr.down(lead - 1.8)
        y = fr.y
        for (ent, w, al), (style, ls, cell, f, size, col), xx in zip(cols, rendus, xs):
            if style in ("lab", "num") and len(cell) > 3 and cell[3]:
                d.box(xx - 1, y + lead - 1.8 + filet - h + 0.2, w, h - 0.4, fill=mix(S.acc, "#FFFFFF", 0.84))
            if style in ("lab", "ref"):
                for i, l in enumerate(ls):
                    if ms:
                        RI.dessiner(d, xx, y - i * lead, l, f, size, col, ms(col))
                    else:
                        d.t(xx, y - i * lead, l, f, size, col)
            elif style == "num":
                gras = len(cell) > 2 and cell[2]
                d.t(xx + w - 3, y, ls[0], CHARTE.GRAS if gras else S.f_b, st, S.ink, "right")
            elif style == "eta":
                ok = cell[2]
                gras = len(cell) > 3 and cell[3]
                colr = S.ok if ok else S.ko
                fnt = CHARTE.GRAS if (gras or not ok) else S.f_b
                d.t(xx + w - 3, y, ls[0], fnt, st, colr, "right")
                if barre is not None and len(cell) > 4 and cell[4] is not None:
                    wb = w - 3 - d.w(ls[0], fnt, st) - 10
                    if wb >= 12:
                        barre(d, xx + 2, y + 0.8, wb, cell[4], colr)
        fr.down(h - (lead - 1.8))
        d.line(fr.x, fr.y + filet, fr.x1, fr.y + filet, mix(S.rule, S.ink, 0.06), 0.4)
    if note:
        if ms:
            fr.down(st * 0.3)
            RI.paragraphe(d, fr, note, S.f_b, st * 0.9, S.mut, ms(S.mut), 1.24, 0, 3)
        else:
            fr.down(st * 1.3)
            d.t(fr.x, fr.y, d.fit(note, S.f_b, st * 0.9, fr.w), S.f_b, st * 0.9, S.mut)
    fr.down(2)
    return fr.y


def chip(d, x, y, txt, f, size, fg, bg, pad=7, h=None, r=None, align="left"):
    w = d.w(txt, f, size) + 2 * pad
    h = h or size + 6.5
    if align == "right":
        x -= w
    d.box(x, y, w, h, fill=bg, r=(h / 2 if r is None else r))
    d.t(x + w / 2, y + h * 0.30, txt, f, size, fg, "center")
    return w
