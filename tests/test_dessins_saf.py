# -*- coding: utf-8 -*-
"""Générateur SAF : LES ÉTIQUETTES DU PLAN ET DES DIAGRAMMES (lot DH, étape 5, E2 ; api_web/dessin_saf.py, classe
``Etiquettes``, et api_web/dessin_efforts_saf.py).

Les défauts d'origine (notes du corpus de l'étape 4) : « BX1 » et « BY2 » cachés sous une surface d'appui à cheval sur le bord
de la dalle ; « treillis haut −48,6 » écrit sur la barre de la zone chargée ; la valeur de la limite sur le bord de la dalle ;
et le liseré blanc des étiquettes imprimé en NOIR sous elles.

Ce que la suite prouve :
  1. le plan, écran et note, sur une famille d'états (rectangles, contours, châssis tourné, décentré, plots, surfaces à cheval sur
     un bord) : aucune étiquette sans place (``REFUS``), aucune sur une autre, aucune sur une surface d'appui ;
  2. les cartes (contrainte, moments) : la valeur de la limite ne traverse pas la ligne de la limite, ni une plaque ;
  3. les diagrammes M(s) et V(s) : aucun nom sur une barre de charge ni sur une autre étiquette ; le « d » d'une abscisse où V se
     lit, à côté de son trait (sur lui, le trait barrait la lettre) ;
  4. le liseré d'un texte s'imprime dans SA couleur, sous le texte ; un texte sans aplat n'imprime que lui ;
  5. MUTATIONS (en mémoire) : la règle de place éteinte, les surfaces d'appui oubliées, le liseré d'avant — chacune rougit.

    /usr/bin/python3.12 tests/test_dessins_saf.py
"""
import io
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, RACINE)

from api_web import dessin_efforts_saf as DE  # noqa: E402
from api_web import dessin_saf as DS  # noqa: E402
from api_web import saf as M  # noqa: E402
from api_web import saf_resultat as SR  # noqa: E402
from rdm.placement import gene  # noqa: E402
from saf.fondation_grue import geometrie as G  # noqa: E402
from saf.fondation_grue import projet as PR  # noqa: E402

OK, KO = [], []


def chk(nom, bon, info=""):
    (OK if bon else KO).append(nom)
    print(("  OK    " if bon else "  ECHEC ") + nom + ("" if bon or info == "" else f"   [{str(info)[:700]}]"), flush=True)


def contour(*pts):
    return {"forme": "contour", "sommets": [[x, y] for x, y in pts]}


COULE = {"type": "coule", "a": 2.0, "b": 2.0, "h": 0.35}
ETATS = [("8 × 8", {}, {}), ("8 × 8, plots", {}, {"plots": COULE}), ("10 × 10, plots", {"Lx": 10.0, "Ly": 10.0}, {"plots": COULE}),
         ("13 × 7", {"Lx": 13.0, "Ly": 7.0}, {}), ("7,4 × 7,4, petit châssis", {"Lx": 7.4, "Ly": 7.4}, {"a": 3.8, "b": 3.8, "plots": dict(COULE, a=3.0, b=3.0)}),
         ("triangle, deux surfaces sur le bord", contour((8, 0), (8, 8), (0, 8)), {}),
         ("en L", contour((0, 0), (10, 0), (10, 5), (6, 5), (6, 9), (0, 9)), {"a": 3.0, "b": 3.0}),
         ("surface d'appui hors de la dalle", {}, {"ex": 1.05})]
ETATS += [(f"châssis tourné de {b}°", {"Lx": 11.0, "Ly": 11.0}, {"beta": float(b)}) for b in (15, 30, 45, 90, 200)]
# (l'état d'une capture du harnais, 24/12/2026 : « 0,500000 » pour « 0,50 », « 0,25 » sous l'échelle des couleurs, « σ max » coupé)
TOURNE = ("tourné de 90°, décentré", {}, {"beta": 90.0, "ex": 0.5, "ey": -0.25})
ETATS += [TOURNE, ("tourné de 90°, décentré à gauche", {}, {"beta": 90.0, "ex": -0.5, "ey": 0.25}),
          ("châssis décentré, plots", {"Lx": 11.0, "Ly": 9.0}, {"ex": 0.8, "ey": -0.45, "plots": COULE}),
          ("décentré de 5 cm", {"Lx": 9.0, "Ly": 9.0}, {"ex": 0.05, "ey": 0.05}),
          ("cotes au bord choisi", {"Lx": 9.0, "Ly": 9.0}, {"ex": 0.4, "ey": 0.2, "repere": 1})]


def modeles():
    """[(nom, élément, modèle)] : les états de la famille."""
    out = []
    for nom, dalle, grue in ETATS:
        el = PR.lire(M._avec(dalle=dalle, grue=grue)["fondations"][0])
        out.append((nom, el, PR.modele(el)))
    return out


def boites(svg):
    """[(texte, taille, boîte)] : les textes d'un dessin, le liseré d'un texte mis à part."""
    out = []
    for x, y, t, ancre, reste, txt in DS._TEXTE_SVG.findall(re.sub(r"<tspan[^>]*>|</tspan>|\u200b", "", svg)):
        if "stroke=" in reste:
            continue
        a = DS._ROTATION.search(reste)
        out.append((txt, float(t), DS._boite_texte(float(x), float(y), txt, float(t), ancre, "font-weight" in reste, float(a.group(1)) if a else 0.0)))
    return out


def fautes(svg, pleins=()):
    """Ce qui se touche dans un dessin : deux textes, un texte et une surface pleine (un polygone du dessin, la barre de l'échelle
    des couleurs) ; un texte qui sort de la feuille ; une cote écrite à plus de trois décimales."""
    B = boites(svg)
    t0 = min((t for _x, t, _b in B), default=1.0)
    out = [(a[0], b[0]) for i, a in enumerate(B) for b in B[i + 1:] if gene(a[2], a[1], b[2], b[1], 7.0 / t0)]
    x0, y0, w, h = (float(x) for x in re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    out += [(txt, "hors de la feuille") for txt, _t, b in B if b.x0 < x0 or b.y0 < y0 or b.x1 > x0 + w or b.y1 > y0 + h]
    out += [(txt, "décimales") for txt, _t, _b in B if re.search(r"\d,\d{4}", txt)]
    # (la barre : trente-deux paliers empilés, un liseré autour)
    for x, y, l, H in re.findall(r'<rect x="([-\d.]+)" y="([-\d.]+)" width="([\d.]+)" height="([\d.]+)" fill="none"', svg):
        x, y, l, H = float(x), float(y), float(l), float(H)
        out += [(txt, "échelle des couleurs") for txt, _t, b in B if b.x0 < x + l and b.x1 > x and b.y0 < y + H and b.y1 > y]
    for poly in pleins:
        poly = [tuple(p) for p in poly]
        for txt, _t, b in B:
            if any(DS._coupe(b, p, q) for p, q in zip(poly, poly[1:] + poly[:1])) or G.dans_polygone((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, poly):
                out.append((txt, "surface d'appui"))
    return out


def plans():
    """(fautes, refus) des plans de la famille : l'écran, et la note à deux tailles de texte."""
    DS.REFUS.clear()
    ko = {}
    for nom, el, m in MODELES:
        v = DS._Vue(m["contour"], list(m["plaques"]) + (m["plots"]["polys"] if m["plots"] else []))
        pleins = [[(v.X(x), v.Y(y)) for x, y in pl] for pl in m["plaques"]]
        for quoi, inter, f in (("écran", True, 1.0), ("note", False, 1.0), ("note, texte grossi", False, 1.7)):
            x = fautes(DS.plan(el, m, None, interactif=inter, ident="t", texte=f), pleins)
            if x:
                ko[f"{nom} ({quoi})"] = x[:3]
    return ko, list(DS.REFUS)


def cartes():
    """(fautes, refus) des cartes : la contrainte (écran et note) et ses diagrammes, sur trois dalles calculées."""
    DS.REFUS.clear()
    ko = {}
    for nom, el, calc, s, ef in CALCULS:
        m = calc["modele"]
        v = DS._Vue(m["contour"], list(m["plaques"]) + (m["plots"]["polys"] if m["plots"] else []))
        pleins = [[(v.X(x), v.Y(y)) for x, y in pl] for pl in m["plaques"]]
        champ = SR.champ(dict(el, vue=dict(el["vue"], carte="sigma", cas=None, k=None)), calc, s)
        limite = DS._limite(champ, float(champ["limite"])) if champ.get("limite") else None
        segs = [((v.X(a[0]), v.Y(a[1])), (v.X(b[0]), v.Y(b[1]))) for a, b in DS.iso_ligne(champ["dalle"], champ["valeurs"], float(champ["limite"]))] \
            if limite else []
        for quoi, inter, carte in (("écran", True, "image"), ("note", False, "vecteur")):
            svg = DS.plan(el, m, champ, interactif=inter, carte=carte, ident="t", texte=1.0 if inter else 1.4)
            x = fautes(svg, pleins)
            x += [(txt, "sa ligne") for txt, _t, b in boites(svg) if txt == limite and any(DS._coupe(b, p, q) for p, q in segs)]
            if x:
                ko[f"{nom} ({quoi})"] = x[:3]
        for b in ef["bandes"]:
            for quoi, svg in (("M", DE.moments(b, 97.3, 97.3, w=380.0)), ("M, treillis faible", DE.moments(b, 20.0, 160.0, w=380.0)),
                              ("V", DE.tranchant(b))):
                barres = [[(float(x), float(y)), (float(x) + float(w), float(y)), (float(x) + float(w), float(y) + 3), (float(x), float(y) + 3)]
                          for x, y, w in re.findall(r'<rect x="([-\d.]+)" y="([-\d.]+)" width="([-\d.]+)" height="3"', svg)]
                x = fautes(svg, barres) + barrees(svg)
                if x:
                    ko[f"{nom}, {quoi} {b['nom']}"] = [(a, "barre de charge" if c == "surface d'appui" else c) for a, c in x[:3]]
    return ko, list(DS.REFUS)


def barrees(svg):
    """Les lettres « d » d'un diagramme V(s) que le trait de leur abscisse traverse."""
    traits = [float(x) for x in re.findall(r'<line x1="([-\d.]+)"[^>]*stroke-dasharray="2 2"', svg)]
    return [("d", "son trait") for txt, _t, b in boites(svg) if txt == "d" and any(b.x0 - 0.5 < x < b.x1 + 0.5 for x in traits)]


def imprime(svg):
    """{(sorte, couleur)} des textes imprimés d'un SVG : la sorte 0 est un aplat, 1 un contour (PyMuPDF)."""
    import pymupdf
    from reportlab.pdfgen import canvas
    from ndc_pdf.svg import peindre_svg
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=(200, 100))
    peindre_svg(c, svg, 0, 0, 200, 100, riche=True)
    c.save()
    return [(s["type"], tuple(round(x, 2) for x in s["color"]), "".join(chr(ch[0]) for ch in s["chars"]))
            for s in pymupdf.open("pdf", b.getvalue())[0].get_texttrace()]


def lisere():
    """Les textes imprimés d'une étiquette du plan : (le liseré, puis le texte), une étiquette du diagramme de même."""
    tete = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">'
    return imprime(tete + DS._texte(100, 50, "P4", 12, DS.APPUI) + "</svg>"), imprime(tete + DE._t_lisere(100, 50, "M+ 81,6", 12, DE.M_PLUS) + "</svg>")


def main():
    global MODELES, CALCULS
    print("== 1. le plan : chaque étiquette à une place libre")
    MODELES = modeles()
    ko, refus = plans()
    chk(f"{len(MODELES)} états, écran et note (deux tailles de texte) : aucune étiquette sur une autre ni sur une surface d'appui, aucune sans place",
        not ko and not refus, (ko, refus[:5]))
    nom, el, m = next(x for x in MODELES if x[0].startswith("triangle"))
    svg = DS.plan(el, m, None, interactif=False, ident="t")
    chk("le triangle : « BX1 » et « BY2 » (leur bande finit sous une surface d'appui) se lisent, au-delà d'elle",
        {"BX1", "BY2"} <= {t for t, _s, _b in boites(svg)} and not fautes(svg))
    print("== 2 et 3. les cartes et les diagrammes")
    CALCULS = []
    for nom, dalle, grue in (("8 × 8", {}, {}), ("10 × 10, plots", {"Lx": 10.0, "Ly": 10.0}, {"plots": COULE}), ("11 × 9, tourné de 30°", {"Lx": 11.0, "Ly": 9.0}, {"beta": 30.0}),
                             TOURNE):
        el = PR.lire(M._avec(dalle=dalle, grue=grue)["fondations"][0])
        calc = M.calculer(el)
        CALCULS.append((nom, el, calc, SR.synthese(el, calc), M.efforts(el, calc)))
    ko, refus = cartes()
    chk("trois dalles calculées : la carte (écran, note) et les diagrammes M(s), V(s) des quatre bandes — la valeur de la limite hors de sa "
        "ligne, aucun nom sur une barre de charge, aucune étiquette sur une autre ni sans place", not ko and not refus, (ko, refus[:5]))
    svgs = [DE.tranchant(b) for *_r, ef in CALCULS for b in ef["bandes"]]
    n = sum(sum(t == "d" for t, _s, _b in boites(x)) for x in svgs)
    chk(f"{len(svgs)} diagrammes V(s) : chaque « d » ({n}) à côté de son trait, dans le cadre", n >= 24 and not any(barrees(x) for x in svgs)
        and all(38 < b.x0 and b.x1 < 374 for x in svgs for t, _s, b in boites(x) if t == "d"), n)
    sur = re.sub(r'<text x="([\d.]+)"([^>]*)text-anchor="(start|end)"([^>]*)>d</text>',
                 lambda m: f'<text x="{float(m.group(1)) + (-2.5 if m.group(3) == "start" else 2.5):.1f}"{m.group(2)}text-anchor="middle"{m.group(4)}>d</text>', svgs[0])
    chk("la place d'avant (« d » centré sur son trait) rougit", len(barrees(sur)) >= 2, barrees(sur))
    print("== 4. le liseré")
    plan_, diag = lisere()
    chk("le liseré d'une étiquette s'imprime en BLANC, avant son texte (plan : « P4 » ; diagramme : « M+ 81,6 »)",
        [x[:2] for x in plan_] == [(1, (1.0, 1.0, 1.0)), (0, (0.85, 0.28, 0.06))] and [x[0] for x in diag] == [1, 0, 0]
        and diag[0][1] == (1.0, 1.0, 1.0), (plan_, diag))
    print("== 5. mutations")
    g0, c0 = DS.Etiquettes._gene, DS.Etiquettes.contour
    DS.Etiquettes._gene = lambda self, b, t: 0
    chk("la règle de place éteinte (chaque étiquette à sa première place) : le plan et les diagrammes rougissent", bool(plans()[0]) and bool(cartes()[0]))
    DS.Etiquettes._gene = g0
    DS.Etiquettes.contour = lambda self, poly, plein=False, leger=False: None if plein else c0(self, poly, False, leger)
    chk("les surfaces d'appui et les barres de charge oubliées : des étiquettes s'y posent", bool(plans()[0]) or bool(cartes()[0]))
    DS.Etiquettes.contour = c0

    def sans_feuille(self, b, t):
        f, self.feuille = self.feuille, None
        try:
            return g0(self, b, t)
        finally:
            self.feuille = f
    DS.Etiquettes._gene = sans_feuille
    ko = cartes()[0]
    DS.Etiquettes._gene = g0
    chk("le bord de la feuille oublié : une étiquette en sort (« σ max 1,38 kg/cm² », châssis tourné)", any(c == "hors de la feuille" for x in ko.values() for _t, c in x), ko)
    y0 = DE._ligne_graduation
    DE._ligne_graduation = lambda c, y: y + 2.6
    ko = cartes()[0]
    DE._ligne_graduation = y0
    chk("la valeur d'une graduation laissée à sa hauteur sur le bord haut du cadre : elle touche l'unité (« 200 » sous « kN », V(s) de BX2, "
        "dalle tournée de 90°)", any(("200", "kN") in x for x in ko.values()), ko)
    import ndc_pdf.svg as S
    l0 = S._lisere
    S._lisere = lambda c, txt, f, t, coul, e, al: S.draw_text(c, 0.0, 0.0, txt, f, t, S.HexColor("#000000"), al)
    chk("le liseré d'avant (le texte repeint en noir) rougit", [x[:2] for x in lisere()[0]] != [(1, (1.0, 1.0, 1.0)), (0, (0.85, 0.28, 0.06))])
    S._lisere = l0
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
