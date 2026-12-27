# -*- coding: utf-8 -*-
"""Les dessins et les vues en tableau du module « Charges sur plancher » sur le site.

Les DESSINS sont ceux du moteur, à l'échelle (plancher/charges/dessin.py : le plan, la coupe sous un appui, le bandeau
du balayage — les mêmes que l'écran d'origine et la note PDF). Le site les HABILLE seulement :

- le plan est rendu en mode « impression » (sans poignées ni invites de clic : sur le site, les positions se saisissent
  dans le cadre Données) ; les infobulles et attributs d'interaction du composant cliquable sont retirés ;
- tout texte venu de l'état (noms d'engins, d'appuis, de plateaux, de filières : un fichier peut en apporter
  n'importe lesquels) est ÉCHAPPÉ avant d'entrer dans le dessin — le moteur les écrit tels quels ;
- les identifiants internes du SVG (motifs de hachure, flèches de cote) reçoivent un préfixe par vue : plusieurs
  dessins vivent dans la même page ;
- le code couleur est celui du site (rouge au-delà de 100 %, vert foncé de 95 à 100 %) : l'orange de l'écran
  d'origine (seuil d'attention 85 %) devient le vert foncé du bureau, au seuil de 95 % (C.niveau).

Les VUES EN TABLEAU (méthode, bibliothèque, détail des vérifications) sont des blocs HTML que la toile affiche à la
place d'un dessin ; leurs styles sont dans site/web/css/modules/plancher.css.
"""
import html
import re
from typing import Callable, Dict, List, Optional

from plancher.charges import bibliotheque as BIB
from plancher.charges import dessin as DS
from plancher.charges import methode as MET
from plancher.charges import operations as OP
from plancher.charges import symboles as SY

from . import commun as C
from . import dessin_formats as DF

ORANGE, ORANGE_F = DS.ORANGE, DS.ORANGE_F
VERT_FONCE, VERT_PALE = "#15803d", "#dcfce7"          # --att et --ok-bg de la charte
SEUILS_SITE = (0.95, 1.0)                              # le code couleur du site : vert foncé dès 95 %, rouge au-delà de 100 %
_TITRE = re.compile(r"<title>.*?</title>", re.S)
_INTERACTION = re.compile(r'\s(?:class="ed(?: [a-z]+)?"|data-(?:group|drag|drag2|dsym|dsym2|key|sym|action)="[^"]*")')
_RACINE = re.compile(r"<svg ([^>]*?)>", re.S)
# (lot DH, étape 5) chaque dessin a trois compositions (``dessin_formats``) : la taille de ses textes est DEMANDÉE au dessin partagé,
# avant qu'il place ses étiquettes. Avant la fusion de l'étape 5, il ne la prend pas encore : une seule composition.
COMPOSE = hasattr(DS, "facteur")
# (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : au téléphone, les graduations du bandeau et les noms du plan dessous à
#  8,9 px.) Une vue qui se compose elle-même (« .chp-vue » : le bandeau du balayage, le plan dessous) garde 4 px de chaque côté de la
#  feuille — css/modules/plancher.css, « padding: 2px 4px 6px » ; copie NOMMÉE, tests/test_plancher_charges_dessin.py la lie. Le bandeau
#  et le plan du téléphone étaient composés pour la feuille entière : 358 px, pour 350.
MARGE_VUE = 8.0
# le plan SOUS le bandeau du balayage : la feuille, moins le bandeau et sa phrase (css/modules/plancher.css, .chp-bal-p)
SOUS_BANDEAU = (((640.0, 490.0), (690.0, 370.0)), ((710.0, 360.0),), tuple((l - MARGE_VUE, h) for l, h in DF.ETROITES))


def echapper(x):
    """Une copie de ``x`` dont chaque chaîne (clés comprises) est échappée pour le HTML : les noms venus d'un fichier
    entrent ainsi dans le SVG comme du texte. Les valeurs de logique du moteur (« hourdis », « ponctuel », « x »…)
    n'ont aucun caractère spécial : l'échappement les laisse intactes."""
    if isinstance(x, str):
        return html.escape(x, quote=True)
    if isinstance(x, dict):
        return {echapper(k) if isinstance(k, str) else k: echapper(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(echapper(v) for v in x)
    return x


def _habiller(svg: str, prefixe: str, ancien: str, titre: str) -> str:
    """Retire l'interaction, préfixe les identifiants, passe au code couleur du site et pose un titre accessible."""
    s = _TITRE.sub("", svg)
    s = _INTERACTION.sub("", s)
    s = s.replace(DS.STYLE, "<style>text{font-family:Inter,system-ui,sans-serif}</style>")
    s = s.replace(f'id="{ancien}', f'id="{prefixe}_').replace(f"url(#{ancien}", f"url(#{prefixe}_")
    s = s.replace(ORANGE_F, VERT_PALE).replace(ORANGE, VERT_FONCE)
    s = s.replace(ORANGE_F.upper(), VERT_PALE).replace(ORANGE.upper(), VERT_FONCE)

    def racine(m):
        attrs = re.sub(r'\s*(?:width|height|style)="[^"]*"', "", m.group(1))
        return f'<svg {attrs} role="img" aria-label="{C.esc(titre)}">'
    return _RACINE.sub(racine, s, count=1)


def _ecran(prefixe: str, titre: str, dessiner: Callable[[str, float], str], feuilles=DF.FEUILLES) -> str:
    """Un dessin, ses trois compositions : ``dessiner(préfixe, k)``, ``k`` ce dont ses textes grossissent."""
    return DF.composer(prefixe, titre, dessiner, feuilles) if COMPOSE else dessiner(prefixe, 1.0)


def _rayon_etiquette(ctx: Dict) -> None:
    """Le nom d'un engin s'écrit sous son symbole, à ``rayon_etiquette`` (mm écran) de son centre ; etat.contexte_dessin
    le place à |dy| + 900 mm, ce qui le faisait chevaucher les étiquettes « P1 · 45 kN » des appuis du bas (capture du
    07/11/2026). Le site le descend sous la plus basse de ces étiquettes, avec la taille de texte du plan (k)."""
    v = DS.Vue(ctx["L"], ctx["B"], ctx.get("sens", 1))
    k = DS.facteur(ctx, v) if COMPOSE else max(1.0, v.largeur_svg / DS.LARGEUR_REF)
    for en in ctx.get("engins", []):
        _, cy = v.s(en["x"], en["y"])
        bas = 0.0
        for ap in en.get("empreintes", []):
            _, y = v.s(ap["x"], ap["y"])
            _, h = v.dims(ap["a"], ap["b"])
            bas = max(bas, y - cy + max(h / 2, 300) + 120 + 340 * k)       # bas de l'étiquette de l'appui (dessin._etiquette)
        en["rayon_etiquette"] = max(en.get("rayon_etiquette", 1600), bas + 60 + DS.FS_S * k)


def plan(ctx: Dict, prefixe: str, feuilles=DF.FEUILLES) -> str:
    """Le plan du plancher à l'échelle (mm), statique : appuis, éléments teintés par leur taux, engins à l'échelle de
    leur fiche, semelles et charges par appui, plateaux et aires efficaces, filières, charges réparties, cotes."""
    base = DS.FS_S * max(1.0, DS.Vue(ctx["L"], ctx["B"], ctx.get("sens", 1)).largeur_svg / DS.LARGEUR_REF)

    def dessiner(ident: str, k: float) -> str:
        c = echapper(dict(ctx))
        c["impression"] = True
        c["seuils"] = SEUILS_SITE
        c["texte"] = k * base                                     # (le plus petit corps voulu, en mm du dessin)
        _rayon_etiquette(c)
        svg, _, _ = DS.plan(c)
        return _habiller(_legende_plan(svg, c), ident, "chp_", "Plan du plancher")
    return _ecran(prefixe, "Plan du plancher", dessiner, feuilles)


def _legende_plan(svg: str, ctx: Dict) -> str:
    """La légende des symboles du plan (celle que l'écran d'origine écrit sous son plan : semelle, plateau, aire efficace,
    filière, couleurs des éléments), dessinée avec les MÊMES symboles, sur une ligne de plus au bas du dessin."""
    v = DS.Vue(ctx["L"], ctx["B"], ctx.get("sens", 1))
    k = DS.facteur(ctx, v)
    y = DS.y_appuis(ctx, v, k) + 380 * k                       # sous la ligne « ● appui » de dessin.plan
    fs, s = DS.FS_S * k, 170 * k
    ns = DS.NS
    items = [(f'<rect x="{{x}}" y="{{y}}" width="{s:.0f}" height="{s:.0f}" fill="{DS.NOIR}"/>', s, "semelle"),
             (f'<rect x="{{x}}" y="{{y}}" width="{s:.0f}" height="{s:.0f}" fill="url(#chp_hc)" stroke="{DS.NOIR}" stroke-width="1" {ns}/>', s, "plateau"),
             (f'<rect x="{{x}}" y="{{y}}" width="{s:.0f}" height="{s:.0f}" fill="none" stroke="{DS.BLEU}" stroke-width="1" stroke-dasharray="40 28" {ns}/>',
              s, "aire efficace"),
             (f'<rect x="{{x}}" y="{{y}}" width="{2.2 * s:.0f}" height="{0.55 * s:.0f}" fill="#cbd5e1" stroke="{DS.NOIR}" stroke-width="1" {ns}/>',
              2.2 * s, "filière"),
             (f'<rect x="{{x}}" y="{{y}}" width="{1.6 * s:.0f}" height="{s:.0f}" fill="{DS.ORANGE_F}" stroke="{DS.ORANGE}" stroke-width="1" {ns}/>',
              1.6 * s, "élément 95–100 %"),
             (f'<rect x="{{x}}" y="{{y}}" width="{1.6 * s:.0f}" height="{s:.0f}" fill="{DS.ROUGE_F}" stroke="{DS.ROUGE}" stroke-width="1" {ns}/>',
              1.6 * s, "&gt; 100 %")]
    gap, esp = 90 * k, 330 * k
    # (lot DH, étape 5) elle se REPLIE à la largeur du dessin, à la taille de ses textes : réduite pour tenir sur une ligne, elle ne se
    # lisait plus sur un plan étroit
    rangs, larges = [[]], [0.0]
    for forme, w, t in items:
        l = w + gap + len(t.replace("&gt;", ">")) * fs * 0.56
        if rangs[-1] and larges[-1] + esp + l > v.largeur_svg - 600:
            rangs.append([])
            larges.append(0.0)
        cx = larges[-1] + (esp if rangs[-1] else 0.0)
        rangs[-1].append((forme, w, t, cx))
        larges[-1] = cx + l
    x = max(300.0, DS.OX if DS.OX + max(larges) <= v.largeur_svg - 300 else 300.0)
    out = []
    for n, rang in enumerate(rangs):
        y += 1.55 * fs if n else 0.0
        out.append(f'<g transform="translate({x:.0f} {y:.0f})">')
        for forme, w, t, cx in rang:
            h = s if "filière" not in t else 0.55 * s
            out.append(forme.format(x=f"{cx:.0f}", y=f"{-0.36 * fs - h / 2:.0f}"))
            out.append(f'<text x="{cx + w + gap:.0f}" y="0" font-size="{fs:.0f}" fill="{DS.GRIS}">{t}</text>')
        out.append("</g>")
    h_neuf = y + 260 * k
    # (l'origine de la feuille : au-dessus de 0 quand le dessin monte, à gauche de 0 quand sa cote grandit — ``dessin.plan``)
    svg = re.sub(r'viewBox="(-?[\d.]+) (-?[\d.]+) ([\d.]+) ([\d.]+)"',
                 lambda m: f'viewBox="{m.group(1)} {m.group(2)} {m.group(3)} {max(float(m.group(4)), h_neuf - float(m.group(2))):.0f}"', svg, count=1)
    return svg.replace("</svg>", "".join(out) + "</svg>", 1)


def coupe(ctx: Dict, prefixe: str) -> str:
    """La coupe transversale sous un appui : éléments voisins, couche de compression, plateau, semelle, charge,
    diffusion à 45° et aire efficace."""
    titre = "Coupe sous l'appui"
    return _ecran(prefixe, titre, lambda ident, k: _habiller(DS.coupe(dict(echapper(dict(ctx)), k=k)), ident, "cpc_", titre))


def bandeau(points: List[Dict], pire: Optional[Dict], x_actuel: float, L: float, prefixe: str) -> str:
    """Le bandeau du balayage : taux du plancher entier selon la position de l'engin, position actuelle, la pire."""
    titre = "Balayage de la position de l'engin"
    large = tuple(tuple((l - MARGE_VUE, 1e9) for l, _h in places) for places in DF.FEUILLES)   # (sa hauteur est libre)
    return _ecran(prefixe, titre, lambda ident, k: _habiller(DS.balayage(points, pire, x_actuel, L, **({"k": k} if COMPOSE else {})), ident, "bal_", titre), large)


def pictogramme(gabarit: Dict, w: int = 84, h: int = 54) -> str:
    """La vignette d'un engin (symbole du moteur, à l'échelle de sa fiche)."""
    return SY.pictogramme(echapper(gabarit), w, h)


# ------------------------------------------------------------------ les vues en tableau
def vue_methode(gabarits: Optional[Dict[str, Dict]] = None, dispo: Optional[Dict[str, Dict]] = None,
                hourdis: Optional[Dict[str, Dict]] = None, params=None) -> str:
    """La méthode : les sections de plancher/charges/methode.py (les MÊMES textes que l'onglet Méthode de l'écran
    d'origine et la page 2 de la note), les références, ce qui reste à transcrire, puis — comme dans l'onglet Méthode
    de l'écran d'origine — la bibliothèque livrée et ajoutée avec ses sources. ``params`` : ceux du cas (ses γG et γQ)."""
    out = '<div class="chp-doc chp-large"><p class="chp-chap">Ce que le calcul vérifie, et la référence de chaque règle.</p>'
    for sec in MET.sections(params) if params is not None else MET.SECTIONS:
        out += f'<h4>{C.esc(sec["titre"])}</h4>' + "".join(f"<p>{C.symb_math(_fr_txt(p))}</p>" for p in sec["paragraphes"])
    out += f'<h4>Références</h4><p>{C.symb_math(" · ".join(MET.REFERENCES))}</p>'
    out += '<h4>À transcrire avant un usage en production</h4><ul>' + "".join(f"<li>{C.symb_math(_fr_txt(x))}</li>" for x in MET.A_TRANSCRIRE) + "</ul>"
    if gabarits is not None:
        out += "<h4>Bibliothèque et sources</h4>" + _tableau_bibliotheque(gabarits, dispo or {}, hourdis or {})
    return out + "</div>"


def _nombre(x, ecrire) -> str:
    """Une donnée numérique d'une fiche écrite par ``ecrire`` ; illisible (pas un nombre) : « abc » (illisible)."""
    try:
        float(x)
    except (TypeError, ValueError):
        return f"« {x} » (illisible)"
    return ecrire(x)


# un texte du moteur posé dans la page (la source d'une fiche : « f_m,k », « M_Rd, V_Rd ») : ses symboles avec leur indice
_dit = getattr(C, "phrase", C.symb_math)           # (``commun.phrase`` : part E3 de la même étape)


def _tableau_bibliotheque(gabarits: Dict[str, Dict], dispo: Dict[str, Dict], hourdis: Dict[str, Dict]) -> str:
    """Les données de bibliothèque (engins, plateaux, hourdis, profilés de filière) et leurs SOURCES — le tableau de
    l'onglet Méthode de l'écran d'origine, avec la vignette de chaque engin."""
    lignes = []
    for nom, g in gabarits.items():
        app = ", ".join(f"{a['nom']} ({C.nb(a['dx'])} ; {C.nb(a['dy'])}) m {C.saisie(a['a'] * 1e3)} × {C.saisie(a['b'] * 1e3)}" for a in g["appuis"])
        typ = f"engin · {g.get('type_appuis', '')}" + (" · générique" if g.get("generique") else " · fiche du fichier")
        lignes.append((f'<span class="chp-pic">{pictogramme(g, 60, 38)}</span>', nom, typ, app, _dit(g.get("source") or "—")))
    for nom, d in dispo.items():
        if d.get("type") == "plateau":
            # lot B (brief v12 § 19.2) : une donnée illisible d'une fiche (fichier modifié à la main : f = « abc ») est écrite
            # telle quelle, entre guillemets — la vue s'affiche (elle levait ValueError et l'écran entier tombait)
            f = OP.resistance_plateau(d, lambda v: f"f = {_nombre(v, C.nb)} MPa")
            dims = " × ".join(_nombre(d.get(k, 0), C.saisie) for k in ("A", "Bp", "t"))
            lignes.append(("", nom, f"plateau · {d.get('origine', '')}", f"{dims} mm · {f}", _dit(d.get("source") or "—")))
        elif d.get("origine") == "fiche":
            sec = d.get("section", {})
            txt = sec.get("profil") or f"rectangle {C.saisie(sec.get('b'))} × {C.saisie(sec.get('h'))} mm sur champ"
            lignes.append(("", nom, "filière · fiche du fichier", f"{txt} · {d.get('materiau', '')}", _dit(d.get("source") or "—")))
    for nom, d in hourdis.items():
        if d.get("catalogue"):                 # une variante d'un catalogue de fabricant : une ligne par catalogue, plus bas
            continue
        lignes.append(("", nom, "hourdis" + (" · générique" if d.get("generique", True) else " · fiche du fichier"),
                       f"M_Rd {C.saisie(d.get('M_Rd') or 0)} · V_Rd {C.saisie(d.get('V_Rd') or 0)} ({d.get('nature', 'Rd')})", _dit(d.get("source") or "—")))
    for k in BIB.resume_catalogues(hourdis):
        lignes.append(("", k["titre"], "hourdis · catalogue du fabricant",
                       f"{len(k['profils'])} profils ({k['profils'][0]} à {k['profils'][-1]}), {k['variantes']} variantes · M_Rd "
                       f"{C.saisie(k['M_min'])} à {C.saisie(k['M_max'])} kN·m · V_Rd {C.saisie(k['V_min'])} à {C.saisie(k['V_max'])} kN par élément ({k['nature']})",
                       C.esc(f"{k['document']} — transcrit dans {k['fichier']}")))
    lignes.append(("", "Profilés", "filières · catalogue", "IPE, HEA, HEB (I_y, W_el, masse)", "catalogue des profilés du site"))
    corps = "".join(f'<tr><td class="chp-pc">{pic}</td><td><b>{C.esc(nom)}</b><span>{C.esc(typ)}</span></td><td>{C.symb_math(contenu)}</td>'
                    f'<td class="chp-src">{src}</td></tr>' for pic, nom, typ, contenu, src in lignes)
    return (f'<p class="chp-meth">Les fiches livrées sont GÉNÉRIQUES et nommées comme telles : '
            f'chaque valeur porte sa source ; une charge par appui absente vaut 0 et bloque le calcul.</p>'
            f'<table class="vtab chp-tab"><thead><tr><th></th><th>Fiche</th><th>Contenu</th><th>Source</th></tr></thead><tbody>{corps}</tbody></table>')


def vue_balayage(b: Dict, x_actuel: float, L: float, legende: str, plan_svg: str, prefixe: str) -> str:
    """Le balayage : le bandeau du taux selon la position de l'engin, la phrase des positions admissibles, puis le plan
    (comme l'écran d'origine, qui montre le plan sous le bandeau)."""
    return (f'<div class="chp-vue chp-bal"><div class="chp-bal-b">{bandeau(b["points"], b["pire"], x_actuel, L, prefixe)}</div>'
            f'<p class="chp-leg">{C.esc(legende)}</p><div class="chp-bal-p">{plan_svg}</div></div>')




def _fr_txt(s) -> str:
    """Un texte du moteur à la française : « y = 3.74 m » → « y = 3,74 m » (les références « E1.P2 » restent) —
    ``methode.a_la_francaise``, la même que la note PDF."""
    return MET.a_la_francaise(s)


FAMILLES_TXT = {"flexion": "Flexion", "tranchant": "Tranchant", "local": "Local", "plateau": "Plateau", "filiere": "Filière",
                "joint": "Joint", "fissuration": "Fissuration", "hypothese": "Hypothèse", "torsion": "Torsion",
                "zone_fissuree": "Zone fissurée"}
STATUTS_TXT = {"info": "info", "non_verifie": "non vérifié", "nok": "non conforme"}


def _puce(t: Optional[float], statut: str = "ok") -> str:
    if t is None or statut not in ("ok", "attention", "nok"):
        txt = (f"{C.pc(C.pct(t))}{C.NBSP}%" if t is not None else "—") if statut == "info" else STATUTS_TXT.get(statut, "—")
        return f'<span class="chip {"r" if statut == "nok" else "c"}">{C.esc(txt)}</span>'
    niv = "r" if statut == "nok" else C.niveau(t)
    return C.chip(C.pct(t), niv)


def _val(x, saisie: bool = False) -> str:
    """Un nombre d'une ligne de vérification : deux décimales sous 10, une au-delà ; une valeur SAISIE (``saisie``, que le
    moteur nomme : R_saisie, adm_saisie) au moins à cette précision, telle que l'état la garde (C.saisie ; lot DH, K5.3c)."""
    if x is None:
        return "—"
    if isinstance(x, (int, float)):
        if x == float("inf"):
            return "∞"
        nd = 2 if abs(x) < 10 else 1
        return C.saisie(x, nd, 3) if saisie else C.fr(x, nd)
    return C.esc(x)


def _adm(e: Dict, cle: str) -> str:
    """La résistance d'un élément (une décimale) : la SAISIE du catalogue d'un hourdis telle que l'état la garde (le moteur
    la nomme « adm_saisie »), la résistance CALCULÉE d'une bande de dalle comme un résultat."""
    return C.saisie(e[cle], 1, 3) if e.get("adm_saisie") else C.fr(e[cle], 1)


def vue_detail(res: Dict, typ: str, nature: str = "service") -> str:
    """Le détail des vérifications (l'expander « Détail des vérifications par élément » de l'écran d'origine) : un
    tableau par élément (moment, tranchant, ce qui gouverne), puis chaque autre vérification avec sa méthode."""
    out = '<div class="chp-vue chp-doc chp-large">'
    if res.get("elements"):
        u = ("kN·m", "kN") if typ == "hourdis" else ("kN·m/m", "kN/m")
        # les noms de ce qui est comparé (audit du 28/11/2026, F12 : « M | M_adm » même pour un hourdis jugé M_Ed ≤ M_Rd)
        lm, lmr, lv, lvr = (x.replace("_", "<sub>", 1) + "</sub>" if "_" in x else x for x in MET.libelles_efforts(typ, nature))
        lignes = "".join(
            f'<tr><td class="nm">{C.esc(e["nom"])}</td><td class="n">{C.fr(e["M_max"], 1)}</td><td class="n">{_adm(e, "M_adm")}</td>'
            f'<td class="n">{_puce(e["taux_M"])}</td><td class="n">{C.fr(e["V_max"], 1)}</td><td class="n">{_adm(e, "V_adm")}</td>'
            f'<td class="n">{_puce(e["taux_V"])}</td><td>{C.esc(e["gouverne"])}</td></tr>' for e in res["elements"])
        out += (f'<h4>Par {"élément" if typ == "hourdis" else "bande de 1 m"}</h4><table class="vtab chp-tab"><thead><tr><th>Élément</th>'
                f'<th class="n">{lm} ({u[0]})</th><th class="n">{lmr}</th><th class="n">η<sub>M</sub></th><th class="n">{lv} ({u[1]})</th>'
                f'<th class="n">{lvr}</th><th class="n">η<sub>V</sub></th><th>gouverne</th></tr></thead><tbody>{lignes}</tbody></table>')
    autres = [v for v in res.get("verifications", []) if not (v["famille"] in ("flexion", "tranchant") and res.get("elements") and typ == "hourdis")]
    ordre = list(dict.fromkeys(["flexion", "tranchant", "torsion", "zone_fissuree", "fissuration", "local", "plateau", "filiere", "joint", "hypothese"] + [v["famille"] for v in autres]))
    for fam in ordre:
        vs = [v for v in autres if v["famille"] == fam]
        if not vs:
            continue
        out += f'<h4>{FAMILLES_TXT.get(fam, C.esc(fam))} · {len(vs)}</h4>'
        if fam == "hypothese":
            out += "<ul>" + "".join(f"<li>{C.symb_math(_fr_txt(v['methode']))}</li>" for v in vs) + "</ul>"
            continue
        for m in dict.fromkeys(v["methode"] for v in vs):
            out += f'<p class="chp-meth"><b>Méthode</b> · {C.symb_math(_fr_txt(m))}</p>'
        lignes = ""
        for v in vs:
            u = f' {v["unite"]}' if v.get("unite") and v["E"] is not None else ""
            lignes += (f'<tr><td class="nm">{C.esc(MET.nom_ligne(v))}</td><td class="n">{_val(v["E"])}{C.esc(u)}</td><td class="n">{_val(v["R"], v.get("R_saisie", False))}{C.esc(u) if v["R"] is not None else ""}</td>'
                       f'<td class="n">{_puce(v["taux"], v["statut"])}</td></tr>')
        out += (f'<table class="vtab chp-tab"><thead><tr><th>Objet</th><th class="n">E (effet)</th><th class="n">R (résistance)</th>'
                f'<th class="n">η</th></tr></thead><tbody>{lignes}</tbody></table>')
    return out + "</div>"
