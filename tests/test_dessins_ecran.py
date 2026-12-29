# -*- coding: utf-8 -*-
"""LES DESSINS DE L'ÉCRAN, sans navigateur (lot DH, étape 5, E2b ; docs/site/DESSINS_ECRAN.md). Le juge au pixel est au harnais
(« dessins:<clé> », site/web/outils/verifier_dessins.js) ; ici, ce qui se lit dans le SVG que le moteur rend :

1. LES COPIES NOMMÉES entre deux langages : les seuils du juge de l'écran et de celui des notes, la plus petite taille d'un texte,
   la largeur qui choisit la composition, la place que la feuille laisse au dessin sur un téléphone (avec et sans établi), les encarts
   et les réserves des soudures, le corps des textes de la bibliothèque.
2. LA TAILLE : aucun texte sous 9 px, au PC, à la tablette et au téléphone, sur chaque dessin des cas de référence et des cas
   construits (tests/etats_dessins_ecran.py), ceux des fenêtres de calcul et des cadres compris ; les cas construits sont acceptés par
   le moteur.
   LES BOÎTES DES LETTRES (tests/boites_dessin.py) : chaque texte de chaque composition, à sa place — aucun n'en touche un autre, ne sort
   du dessin, n'est couvert par une forme ni traversé par un trait peints après lui.
3. LES COMPOSITIONS d'un dessin : le même dessin (les mêmes pièces cliquables, les mêmes cotes), des identifiants à elles, chaque
   motif trouvé dans la sienne ; la vignette n'en garde qu'une.
4. LES CAS QUI ONT COÛTÉ : la poutre continue 8 + 2 m (« R_B » sur « R_C »), le gousset par défaut (le taux sur le nom de la charge),
   le profilé soudé (« V_y » de la saisie et « V_y » du joint), l'attache d'une cote du kit sur le nombre d'une autre.
5. LES MUTATIONS : chaque contrôle rougit quand on casse ce qu'il garde.

    /usr/bin/python3.12 tests/test_dessins_ecran.py                 (deux à trois minutes)
    /usr/bin/python3.12 tests/test_dessins_ecran.py bois sol        (la section 2 et la section 3 sur ces modules)
    /usr/bin/python3.12 tests/test_dessins_ecran.py mutations       (les sections 4 et 5, sur les dessins de deux modules)

Les dessins partagés avec une note (cornière, assemblages, garde-corps, plancher) tiennent leur taille par ``acier/etiquettes.py`` et
``plancher/charges/dessin.py``, la carte du Générateur SAF ses étiquettes par ``api_web/dessin_saf.Etiquettes`` (part E2 de la même étape) :
absents, ces modules sont dits et sautés à la section 2."""
import json
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

import boites_dessin as BD  # noqa: E402
import compositions_dessin as CD  # noqa: E402
import etats_dessins_ecran as ETATS  # noqa: E402
import feuilles_ecran as FE  # noqa: E402
from acier.soudures import schemas as SCH  # noqa: E402
from api_web import biblio_poutres_dessin as BPD  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import dessin_barre as DB  # noqa: E402
from api_web import dessin_biblio_enrobage as DBE  # noqa: E402
from api_web import dessin_formats as DF  # noqa: E402
from api_web import dessin_kit as DK  # noqa: E402
from api_web import dessin_plancher as DP  # noqa: E402
from api_web import dessin_saf as DSAF  # noqa: E402
from api_web import soudures_dessin as SD  # noqa: E402
from outils_notes import juge_dessins as JN  # noqa: E402
from rdm import placement as PL  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append(nom)
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"\n        | {str(info)[:1500]}"), flush=True)


def lire(*chemin):
    with open(os.path.join(RACINE, *chemin), encoding="utf-8") as f:
        return f.read()


# ====================================================================== 1. les copies nommées
def constante(js, nom):
    m = re.search(rf"^const {nom} = ([^;]+);", js, re.M)
    return eval(m.group(1), {}) if m else None  # noqa: S307 — « 1 / 6 », « 0.5 »


def regle(css, selecteur, propriete):
    """La valeur (px) de ``propriete`` dans la règle ``selecteur`` (la dernière qui la donne)."""
    v = None
    for m in re.finditer(re.escape(selecteur) + r"\s*\{([^}]*)\}", css):
        p = re.search(rf"(?:^|;|\s){propriete}:\s*(-?[\d.]+)px", m.group(1))
        v = float(p.group(1)) if p else v
    return v


def encarts_du_css(css):
    """{encart: {au téléphone: (largeur, hauteur, à droite, en haut — ou, négatif, en bas)}} des règles « data-sd-encart »."""
    tel = css.index("@media", css.index("LE TÉLÉPHONE")) if "LE TÉLÉPHONE" in css else css.rindex("@media", 0, css.index("top: auto; bottom: 8px"))
    base = 'body[data-module="soudures"][data-disposition="phrase"] .sheet .draw > svg[data-sd-encart]'
    out = {}
    for nom in ("elevation", "coupe"):
        out[nom] = {}
        for etroit, morceau in ((False, css[:tel]), (True, css[tel:])):
            tout, sien = base, base.replace("data-sd-encart]", f'data-sd-encart="{nom}"]')
            lu = lambda p: next((v for v in (regle(morceau, s, p) for s in (sien, tout)) if v is not None), None)  # noqa: E731
            haut = lu("top")
            if etroit and nom == "elevation":
                haut = None
            out[nom][etroit] = (lu("width"), lu("height"), lu("right"), haut if haut is not None else -lu("bottom"))
    return out


JUGE = lire("site", "web", "outils", "juge_dessins.js")
# les feuilles, telles que le navigateur les applique (28/12/2026 : une taille de police y est le NOM d'un jeton de la
# charte ; les constantes du moteur se lient à sa VALEUR — tests/feuilles_ecran.py)
SOUD = FE.appliquee(lire("site", "web", "css", "modules", "soudures.css"))
AUTRES = FE.appliquee(lire("site", "web", "css", "bibliotheque-autres.css"))
SAF = FE.appliquee(lire("site", "web", "css", "modules", "saf.css"))
CHARTE = FE.appliquee(lire("site", "web", "css", "charte.css"))
ETABLI = FE.appliquee(lire("site", "web", "css", "etabli.css"))
SITE = FE.appliquee(lire("site", "web", "css", "site.css"))
TELEPHONE = 390.0                # (px) le téléphone du contrôle (site/web/outils/verifier_dessins.js, FORMATS.telephone)


def places_du_telephone(charte=CHARTE, etabli=ETABLI, site=SITE):
    """{la mise en page : la largeur (px) qu'elle laisse au dessin sur le téléphone} : l'écran, moins les côtés de la toile, le filet de
    la feuille et les côtés du dessin. « avec établi » : etabli.css ; « sans établi » (Données béton, Enrobage, Tableau des armatures,
    Catalogue) : le filet de la charte, les côtés que le bloc du téléphone de site.css lui surcharge. None : une règle n'est plus lue."""
    def px(css, motif):
        m = re.search(motif, css)
        return float(m.group(1)) if m else None
    tel = site[site.index("téléphone : 700 px et moins"):] if "téléphone : 700 px et moins" in site else ""
    lus = {"avec établi (etabli.css)": (px(etabli, r'\[data-etabli="compact"\] \.stage \{ padding: [\d.]+px ([\d.]+)px [\d.]+px; \}'),
                                        px(etabli, r'\[data-etabli="compact"\] \.sheet \{ border: ([\d.]+);'),
                                        px(etabli, r'\[data-etabli="compact"\] \.sheet \.draw \{ padding: [\d.]+px ([\d.]+)px [\d.]+px; \}')),
           "sans établi (site.css, 700 px au plus)": (px(tel, r"\n  \.stage \{ padding-left: ([\d.]+)px; padding-right: \1px; \}"),
                                                     px(charte, r"\n\.sheet \{[^}]*border: ([\d.]+)px solid"),
                                                     px(tel, r"\n  \.sheet \.draw\.dessin \{ padding-left: ([\d.]+)px; padding-right: \1px; \}"))}
    return {nom: None if None in v else TELEPHONE - 2 * sum(v) for nom, v in lus.items()}


def copies(juge=JUGE, soud=SOUD, autres=AUTRES, style=DF.STYLE, charte=CHARTE, etabli=ETABLI, site=SITE):
    """Les copies qui divergent : [« quoi : ici / là »]."""
    ko = []
    for mise_en_page, l in places_du_telephone(charte, etabli, site).items():
        if l != DF.ETROITES[0][0]:
            ko.append(f"ETROITES {DF.ETROITES[0][0]} px : la feuille {mise_en_page} laisse {l} px au dessin sur un téléphone de {TELEPHONE:.0f} px")
    for nom in ("COTE_A_COTE", "DESSUS", "VISIBLE"):
        if abs((constante(juge, nom) or 0) - getattr(JN, nom)) > 1e-12:
            ko.append(f"{nom} : juge de l'écran {constante(juge, nom)}, juge des notes {getattr(JN, nom)}")
    if (BD.COTE_A_COTE, BD.DESSUS, BD.COUVERT) != (JN.COTE_A_COTE, JN.DESSUS, round(1 - JN.VISIBLE, 9)):
        ko.append(f"les seuils du juge des boîtes : {BD.COTE_A_COTE, BD.DESSUS, BD.COUVERT}")
    if constante(juge, "PETIT") != DF.PETIT or SCH.PX_TEXTE != DF.PETIT:
        ko.append(f"PETIT : juge {constante(juge, 'PETIT')}, dessin_formats {DF.PETIT}, soudures/schemas {SCH.PX_TEXTE}")
    for nom in ("SEUIL", "SERREE"):
        if f"@container feuille (max-width:{getattr(DF, nom)}px)" not in style:
            ko.append(f"{nom} {getattr(DF, nom)} absent de la feuille de style du dessin")
    for media, fichier, sien in (("(max-width: 700px)", "charte.css", "(max-width:700px)"),
                                 ("(min-width: 701px) and (max-width: 1199px) and (orientation: landscape)", "site.css",
                                  "(min-width:701px) and (max-width:1199px) and (orientation:portrait)")):
        if f"@media {media} {{" not in lire("site", "web", "css", fichier) or f"@media screen and {sien}{{" not in style:
            ko.append(f"la mise en page « {media} » ({fichier}) et celle du dessin « {sien} » ne se tiennent plus")
    lus = encarts_du_css(soud)
    for nom, d in SD.ENCARTS.items():
        for etroit, (l, h, droite, haut) in d.items():
            x = lus[nom][etroit]
            # (au téléphone, le dessin commence sous la barre : le haut de l'encart se compte depuis lui)
            vu = (x[0], x[1], x[2], x[3] - SD.BARRE if etroit and x[3] > 0 else x[3])
            if vu != (l, h, droite, haut):
                ko.append(f"encart {nom}{' au téléphone' if etroit else ''} : css {vu}, dessin {(l, h, droite, haut)}")
    tel = soud[soud.index("top: auto; bottom: 8px") - 400:]
    if not re.search(rf"\.draw \{{ padding: {SD.BARRE}px 0 0; \}}", tel):
        ko.append(f"BARRE {SD.BARRE} : la marge haute du dessin au téléphone")
    bas = re.search(r'\.view\[data-vue="efforts"\][^{]*data-sd-encart="elevation"\] \{ bottom: (\d+)px; \}', soud)
    if not bas or float(bas.group(1)) != SD.RESERVES[True][1] + 8:
        ko.append(f"RESERVES : l'élévation de la vue Efforts au téléphone, bas {bas and bas.group(1)} px, réserve {SD.RESERVES[True][1]} + 8")
    corps = re.search(r"\.rdm-svg text \{ font-size: ([\d.]+)px", autres)
    if not corps or float(corps.group(1)) != BPD.CORPS:
        ko.append(f"CORPS : css {corps and corps.group(1)}, biblio_poutres_dessin {BPD.CORPS}")
    return ko


# ====================================================================== 2. la taille des textes
def compositions(svg):
    """[(les places où elle se lit, son <svg>)] d'un dessin : ses compositions, sinon lui-même partout."""
    c = CD.compositions(svg)
    if len(c) == 1:
        return [(DF.PC + DF.DEBOUT + DF.ETROITES, svg)]
    # (la vue « Barre » du choix de profilé : son en-tête prend deux lignes à cinq travées, le dessin a 50 px de moins à la tablette debout)
    debout = DF.DEBOUT_BASSE if DB.TITRE_BARRE[:28] in svg[:600] else DF.DEBOUT
    places = {"l": DF.PC if "m" in c else DF.PC + debout, "m": debout, "e": DF.ETROITES}
    return [(places[n], m) for n, m in c.items()]


def serrees(svgs):
    """Sur une toile serrée (petit portable, petite tablette couchée), la composition que la page montre est celle dont les textes sont
    les plus grands, dès que la large n'y tient pas 9 px : [(px, ce qu'on montrerait autrement)] des dessins où ce n'est pas vrai."""
    ko = []
    for n, s in svgs:
        c = CD.compositions(s)
        if "e" not in c:
            continue
        l, e = (DF.taille(c[x], DF.SERREES) for x in "le")
        montree = "e" if re.match(r'\s*<svg\b[^>]*\sclass="[^"]*\bdxp\b', s) else "l"
        if montree != ("e" if l < min(DF.PETIT, e) else "l"):
            ko.append(f"{n} : large {l:.1f} px, étroite {e:.1f} px, montre « {montree} »")
    return ko


def tailles(svg, places=None):
    """[(px, texte)] de chaque texte de chaque composition, à sa place la plus serrée (``places`` : { composition : ses places }, hors de
    la toile). Une taille donnée par la feuille de style de la page (les bibliothèques) n'est pas lue ici."""
    out = []
    for places, morceau in compositions(svg) if places is None else [(places[n], m) for n, m in CD.compositions(svg).items()]:
        l, h = DF.cadre(morceau)
        k = min(min(pl / l, ph / h) for pl, ph in places)

        def va(e, fs):
            m = re.search(r"font-size:\s*([\d.]+)", e.get("style") or "") or re.match(r"([\d.]+)(?:px)?$", e.get("font-size") or "")
            fs = float(m.group(1)) if m else fs
            if e.tag.rsplit("}", 1)[-1] == "text":
                t = "".join(e.itertext()).strip()
                if t and fs:
                    out.append((fs * k, t))
                return
            for c in e:
                va(c, fs)
        va(BD.arbre(morceau), None)
    return out


def petits(svg, seuil=DF.PETIT - 0.05, places=None):
    return sorted({(round(px, 1), t) for px, t in tailles(svg, places) if px < seuil})


# {module : pourquoi} des dessins dont un trait fin passe encore sur un texte : la file de ces traits est dans un fichier d'une autre part
TRAVERSES = {"saf": "la carte peint ses traits et ses noms dans api_web/dessin_saf.py (part E2)"}


def genes(svg, places=None, vus={}):
    """[ce que le juge des boîtes trouve] dans chaque composition d'un dessin, à ses places ; un même dessin n'est jugé qu'une fois."""
    out = []
    for p, morceau in compositions(svg) if places is None else [(places[n], m) for n, m in CD.compositions(svg).items()]:
        cle = (re.sub(r'id="[^"]*"|url\(#[^)]*\)', "", morceau), tuple(p))
        if cle not in vus:
            vus[cle] = BD.juger(morceau, p)
        out += vus[cle]
    return out


def hors_toile(rep):
    """[(où, le <svg>, ses places)] des dessins à texte d'une réponse qui ne sont pas des vues : un croquis dans un cadre de la note, un
    diagramme dans une fenêtre de calcul (Générateur SAF)."""
    out = []
    for champ in ("donnees", "resultat", "volets"):
        for m in re.finditer(r"<svg\b", rep.get(champ) or ""):
            svg = CD.ferme(rep[champ][m.start():])
            if "<text" in svg and not any(svg in x for _o, x, _p in out):
                l = regle(SAF, ".sf-l-reac .sf-num", "width") if 'class="sf-num"' in svg else None
                out.append((champ, svg, {"l": ((l, 1e9),)} if l else {"l": DF.FENETRE, "e": DF.FENETRE_ETROITE}))
    return out


# ====================================================================== 3. les compositions
def mal_composees(svg):
    """Ce qui distingue deux compositions d'un dessin, ou ce qui manque à l'une : [« … »]."""
    ko = []
    ids = re.findall(r'\sid="([^"]+)"', svg)
    double = sorted({i for i in ids if ids.count(i) > 1})
    if double:
        ko.append(f"identifiants répétés {double[:4]}")
    morceaux = compositions(svg)
    seles = []
    for _places, m in morceaux:
        siens = set(re.findall(r'\sid="([^"]+)"', m))
        perdus = sorted({r for r in re.findall(r'url\(#([^)]+)\)|href="#([^"]+)"', m) for r in r if r and r not in siens})
        if perdus:
            ko.append(f"références hors de leur composition {perdus[:4]}")
        seles.append({(a, v) for a, v in re.findall(r'\s(data-(?:sel|cote|plan-cote|plan-clic|key|sd-nom))="([^"]*)"', m)})
    if any(s != seles[0] for s in seles):
        ko.append(f"pièces ou cotes différentes d'une composition à l'autre {[sorted(s ^ seles[0])[:4] for s in seles if s != seles[0]]}")
    return ko


def vignettes(svgs):
    """``vignetteDe`` (js/toile.js) jouée par node sur ces dessins."""
    js = ("import { readFileSync } from 'fs'; const { vignetteDe } = await import(process.argv[1]);"
          "process.stdout.write(JSON.stringify(JSON.parse(readFileSync(0, 'utf8')).map(vignetteDe)));")
    r = subprocess.run(["node", "--input-type=module", "-e", js, "file://" + os.path.join(RACINE, "site", "web", "js", "toile.js")],
                       input=json.dumps(svgs), capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    return json.loads(r.stdout)


# les soudures : le moteur dessine pour la toile que la page lui envoie ; les encarts posés dessus ont leur taille dans la page
TOILES = {"PC": (900.0, 640.0), "tablette": (780.0, 700.0), "téléphone": (390.0, 560.0)}


def freres(fragment):
    """Les <svg> d'une vue, côte à côte : le dessin, puis ses encarts."""
    out, i = [], fragment.find("<svg")
    while i >= 0:
        out.append(CD.ferme(fragment[i:]))
        i = fragment.find("<svg", i + len(out[-1]))
    return out


def sur_leur_toile(ident, etat):
    """[(nom, le <svg>, ses places)] des dessins d'une soudure, au PC, à la tablette et au téléphone."""
    out = []
    for nom, (w, h) in TOILES.items():
        tel = w < SD.TELEPHONE
        e = dict(json.loads(json.dumps(etat)), toile={"largeur": w, "hauteur": h})
        rep = json.loads(ETATS.CE.traiter(json.dumps({"module": "soudures", "action": "calculer", "etat": e})))
        for v in rep["vues"]:
            for svg in freres(v["svg"]):
                encart = re.match(r'<svg\b[^>]*\sdata-sd-encart="(\w+)"', svg)
                place = SD.ENCARTS[encart.group(1)][tel][:2] if encart else (w, h - (SD.BARRE if tel else 0))
                out.append((f"{ident} {v['cle']} ({nom})", svg, {"l": (place,)}))
    return out


def main(modules):
    seules = modules == ["mutations"]
    modules = ["poutre", "enrobage"] if seules else modules
    print("— 1. les copies nommées")
    chk("les seuils des deux juges, la taille mini, le seuil du téléphone, les encarts, la barre, la réserve et le corps se tiennent", not copies(), copies())

    print("— 2. la taille des textes, 3. les compositions")
    attendent = set() if DK.ET is not None else {"corniere", "assemblages", "garde_corps"}
    attendent |= set() if DP.COMPOSE else {"plancher"}
    etats, refus = ETATS.etats(modules or None)
    chk("chaque cas construit est accepté par le moteur", not refus, refus[:6])
    svgs, ailleurs, toiles = {}, {}, []
    for cle, liste in etats.items():
        for x in liste:
            if cle == "soudures":
                toiles += sur_leur_toile(x["id"], x["etat"])
            rep = json.loads(ETATS.CE.traiter(json.dumps({"module": cle, "action": "calculer", "etat": x["etat"]})))
            for v in rep["vues"]:
                if re.match(r"\s*<svg", v.get("svg") or ""):
                    svgs.setdefault(cle, []).append((f"{x['id']} {v['cle']}", v["svg"]))
            for ou, svg, places in hors_toile(rep):
                ailleurs.setdefault(cle, {}).setdefault(svg, (f"{x['id']} {ou}", places))
    for cle, l in svgs.items():
        faux = [f"{n} : « {t} » {px} px" for n, s, places in (toiles if cle == "soudures" else [(n, s, None) for n, s in l])
                for px, t in petits(s, places=places)[:2]]
        if cle in attendent:
            print(f"..   {cle} : {len(l)} dessins, {len(faux)} textes sous 9 px — la composition attend la part E2 (acier/etiquettes.py, plancher/charges/dessin.py)")
        else:
            chk(f"{cle} : aucun texte sous 9 px, au PC, à la tablette, au téléphone ({len(l)} dessins)", not faux, faux[:10])
            faux = sorted({f"{n} : {f}" for n, s, places in (toiles if cle == "soudures" else [(n, s, None) for n, s in l]) for f in genes(s, places)})
            dit = f"{cle} : aucun texte n'en touche un autre, ne sort du dessin, n'est couvert ni traversé — les boîtes des lettres, chaque composition à sa place"
            if cle == "saf" and not hasattr(DSAF, "Etiquettes"):
                print(f"..   {dit} : {len(faux)} — les étiquettes de la carte attendent la part E2 (api_web/dessin_saf.py)")
            else:
                traverses = [f for f in faux if "traversé" in f] if cle in TRAVERSES else []
                if traverses:
                    print(f"..   {cle} : {len(traverses)} textes traversés d'un trait fin — {TRAVERSES[cle]} : {'; '.join(traverses[:4])}")
                chk(dit, len(faux) == len(traverses), "\n".join(f for f in faux if f not in traverses)[:2000])
        hors = ailleurs.get(cle, {})
        if hors:
            faux = [f"{n} : « {t} » {px} px" for s, (n, places) in hors.items() for px, t in petits(s, places=places)[:2]]
            chk(f"{cle} : aucun texte sous 9 px dans un dessin d'une fenêtre ou d'un cadre ({len(hors)} dessins)", not faux, faux[:10])
            faux = sorted({f"{n} : {f}" for s, (n, places) in hors.items() for f in genes(s, places)})
            chk(f"{cle} : … ni aucun texte qui en touche un autre, sorte du dessin, soit couvert ou traversé", not faux, "\n".join(faux[:12]))
            l = l + [(n, s) for s, (n, _p) in hors.items()]
        mal = [f"{n} : {'; '.join(m)}" for n, s in l for m in [mal_composees(s)] if m]
        chk(f"{cle} : les compositions d'un dessin portent les mêmes pièces, des identifiants à elles", not mal, mal[:6])
    if not svgs:
        return
    tous = [s for l in svgs.values() for _n, s in l]
    vus = vignettes(tous)
    mal = []
    for s, v in zip(tous, vus):
        try:
            for morceau in freres(v):
                BD.arbre(morceau)
        except ValueError as e:
            mal.append(f"{e} : {v[:90]}")
            continue
        if "dx-e" in v or "dx-m" in v or (s != v and len(v) >= len(s)):
            mal.append(v[:120])
    chk(f"la vignette d'une note garde une seule composition, un dessin entier ({len(tous)} dessins)", not mal, mal[:4])
    fixes = [x for cle, l in svgs.items() if cle != "soudures" for x in l]
    mal = serrees(fixes)
    chk("sur une toile serrée (1 280 × 800, 1 024 × 768), la page montre la composition la plus lisible", not mal, mal[:6])
    portables = sorted((max(DF.taille(c, DF.SERREES) for c in (d["l"], d.get("e", d["l"]))), n) for n, s in fixes for d in [CD.compositions(s)]) or [(9.0, "—")]
    print(f"..   toile serrée : plus petit texte {portables[0][0]:.1f} px ({portables[0][1]}) ; {sum(p < DF.PETIT - 0.05 for p, _n in portables)} dessins sur "
          f"{len(portables)} sous 9 px")

    if modules and not seules:
        return
    print("— 4. les cas qui ont coûté")
    chk("bibliothèque, poutre continue 8 + 2 m : « R_B » et « R_C », « M_B » et « M_C » ne se touchent pas", not poutre_huit_deux(), poutre_huit_deux())
    chk("soudures, gousset par défaut : le taux ne couvre pas le nom de la charge", not gousset(), gousset())
    chk("soudures, profilé sur platine : la vue de face écrit les efforts sous le nom et la valeur de leur champ", not profile(), profile())
    chk("flambement, la légende des courbes : « λ̄ = … » ne touche pas le nom de l'axe au-dessus de lui (la barre du λ compte)", not surligne(), surligne())
    chk("dessins du kit : un titre sur deux lignes garde son interligne quand il grandit, et s'écarte de l'échelle qu'il surmonte", not titre_kit(), titre_kit())
    chk("dessins du kit : l'attache d'une cote passe sous le nombre d'une autre ; chaque nombre garde ses groupes et ses gestes", not cotes_kit(), cotes_kit())

    print("— 5. les mutations")
    chk("mutation : un seuil du juge changé (VISIBLE 0,5) → rouge", bool(copies(juge=JUGE.replace("const VISIBLE = 0.85", "const VISIBLE = 0.5"))))
    chk("mutation : un encart élargi dans la feuille de style → rouge", bool(copies(soud=SOUD.replace("width: 190px !important", "width: 230px !important"))))
    chk("mutation : la toile du téléphone rendue à ses marges d'avant (10 px de côté, sans établi : 332 px de dessin pour 358) → rouge",
        bool(copies(site=SITE.replace("  .stage { padding-left: 6px; padding-right: 6px; }", "  .stage { padding-left: 10px; padding-right: 10px; }")
                    .replace("  .sheet .draw.dessin { padding-left: 9px; padding-right: 9px; }", "  .sheet .draw.dessin { padding-left: 18px; padding-right: 18px; }"))))
    chk("mutation : le seuil du téléphone déplacé dans la feuille de style du dessin → rouge", bool(copies(style=DF.STYLE.replace("480px", "400px"))))
    s = next(x for x in tous if 'class="dx' in x[:200])
    chk("mutation : les textes de la composition du téléphone à 80 % → rouge", bool(petits(rapetisser(s, 0.8))), "aucun texte sous 9 px")
    large = CD.compositions(s)["l"]
    for nom, faute in fautives(large).items():
        chk(f"mutation : {nom} → rouge (les boîtes des lettres)", bool(BD.juger(faute, DF.PC)) and not BD.juger(large, DF.PC), BD.juger(large, DF.PC)[:3])
    chk("mutation : la composition du PC servie au téléphone (celle d'avant l'étape 5) → rouge", bool(petits(servir_large(tous))), "aucun texte sous 9 px")
    chk("mutation : une cote cliquable retirée d'une composition → rouge", any(bool(mal_composees(sans_une_piece(x))) for x in tous if 'data-sel="' in x and 'class="dx' in x[:200]))
    libre, SCH._libre = SCH._libre, lambda prims, txt, fs, candidats: candidats[0]
    try:
        chk("mutation : le taux du gousset à sa place fixe (celle d'avant l'étape 5) → rouge", bool(gousset()))
    finally:
        SCH._libre = libre
    placer, PL.Placeur.libre = PL.Placeur.libre, lambda self, b, taille: True
    try:
        chk("mutation : la poutre 8 + 2 m sans la place libre → rouge", bool(poutre_huit_deux()))
    finally:
        PL.Placeur.libre = placer
    dessus, DK.noms_dessus = DK.noms_dessus, lambda svg: svg
    try:
        chk("mutation : les cotes du kit peintes dans l'ordre de leur schéma → rouge", bool(cotes_kit()))
    finally:
        DK.noms_dessus = dessus
    chk("mutation : « λ̄ = … » à sa place d'avant, trois points plus haut → rouge", bool(surligne(3.0)))
    chk("mutation : un identifiant commun à deux compositions → rouge", bool(mal_composees(re.sub(r'<svg class="dx-([le])', r'<svg id="commun" class="dx-\1', s))))


def surligne(remonte=0.0):
    """La légende des courbes de flambement (HL 1100 de 20 m) : « λ̄ = … » sous « y-y · courbe a », « z-z · … », « torsion · … » ;
    ``remonte`` : sa ligne plus haut."""
    _e, vues, refus = ETATS._jouer("flambement", ETATS.DURS["flambement"][1][1])
    if refus:
        raise RuntimeError(refus)
    svg, n = re.subn(r'(<text\b[^>]*\sy=")([\d.]+)("[^>]*><tspan text-decoration="overline">λ</tspan> = )',
                     lambda m: f"{m.group(1)}{float(m.group(2)) - remonte:.2f}{m.group(3)}", CD.pc(next(v["svg"] for v in vues if v["cle"] == "courbes")))
    # (26/12/2026, la suite SUIT : la torsion d'un I ou d'un H a son point et sa ligne — second audit du 24/12 ; trois lignes, avec les deux axes)
    return BD.juger(svg, DF.PC) if n == 3 else [f"« λ̄ = … » : {n} lignes lues"]


def titre_kit():
    """Le titre d'une échelle de couleurs (cornière, la carte des contraintes) : « σ_éq N/mm² » sur « taux σ_éq / σ_adm », de 4 à 8 unités."""
    lignes = [dict(t="text", cls=["tx2"], x=10.0, y=y, txt=t, size=4.0, anchor="middle") for y, t in ((5.0, "σ_éq N/mm²"), (10.0, "taux σ_éq / σ_adm"))]
    haut = [p["y"] for p in DK._ecarter(lignes, [dict(p, size=8.0) for p in lignes], 50.0)]
    bas = [p["y"] for p in DK._ecarter(lignes, [dict(p, size=8.0) for p in lignes], 0.0)]
    return [] if haut == [-4.0, 6.0] and bas == [9.0, 19.0] else [f"au-dessus : {haut} ; dessous : {bas}"]


def cotes_kit():
    """Deux cotes du kit (assemblages, garde-corps, cornière) : la ligne d'attache de la seconde passe sur le nombre de la première."""
    etiquette = '<g class="dl{}" transform="translate({} {})"><rect class="hit" x="-26" y="-12" width="52" height="15" fill="#fff"/><text text-anchor="middle" font-size="12">{}</text></g>'
    svg = ('<svg viewBox="0 0 200 120"><style>.dm path{}</style><rect x="20" y="40" width="100" height="60" fill="#dde"/>'
           '<g class="dm calc"><path class="ext" d="M20,40V10M120,40V10" stroke="#9db" stroke-width=".5" fill="none"/>'
           '<path class="dln" d="M20,15H120" stroke="#123" stroke-width=".8" fill="none"/>' + etiquette.format(' ed" data-key="a', 70, 12, "a = 100") + "</g>"
           '<g class="pc" data-sel="n" tabindex="0"><g class="dm"><path class="ext" d="M70,60V2" stroke="#9db" stroke-width=".8" fill="none"/>'
           + etiquette.format("", 150, 100, "b 8") + "</g></g></svg>")
    net = DK.noms_dessus(svg)
    fautes = BD.juger(net, ((200.0, 120.0),))
    for motif in ("<text[^>]*>[^<]*</text>", "<path[^>]*>", "<rect[^>]*>", 'data-key="[^"]*"'):
        if sorted(re.findall(motif, svg)) != sorted(re.findall(motif, net)):
            fautes.append(f"{motif} : perdu ou doublé")
    for groupes in ('<g class="dm calc"><g class="dl ed" data-key="a"', '<g class="pc" data-sel="n"><g class="dm"><g class="dl"'):
        if groupes not in net:
            fautes.append(f"{groupes} : l'étiquette a perdu ses groupes")
    return fautes


def fautives(svg):
    """{la faute : la composition où elle est faite} — sur son premier texte droit d'au moins trois lettres."""
    m = next(m for m in re.finditer(r"<text\b[^>]*>.*?</text>", svg, re.S) if "transform" not in m.group(0).split(">")[0]
             and 'font-size="' in m.group(0).split(">")[0] and len(re.sub(r"<[^>]*>", "", m.group(0)).strip()) > 2)
    t = m.group(0)
    corps = float(re.search(r'font-size="([\d.]+)"', t).group(1))
    (x0, y0, x1, y1) = BD.relever(f'<svg viewBox="0 0 1 1">{t}</svg>')[0][0][3]
    pousse = lambda dx: t.replace("<text", f'<text transform="translate({dx:.2f} 0)"', 1)      # noqa: E731
    xm = (x0 + x1) / 2
    trait = f'<line x1="{xm:.2f}" y1="{y0 - corps:.2f}" x2="{xm:.2f}" y2="{y1 + corps:.2f}" stroke="#15181F" stroke-width="{0.06 * corps:.2f}"/>'
    return {"un texte cloné et décalé de 0,3 em": svg[:m.end()] + pousse(0.3 * corps) + svg[m.end():],
            "un texte cloné juste sous lui, à 0,02 em": svg[:m.end()] + t.replace("<text", f'<text transform="translate(0 {y1 - y0 + 0.02 * corps:.2f})"', 1) + svg[m.end():],
            "un fond blanc peint après un texte": svg[:m.end()] + f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{(x1 - x0) / 2:.2f}" height="{y1 - y0:.2f}" fill="#ffffff"/>' + svg[m.end():],
            "un trait fin peint après un texte, en travers": svg[:m.end()] + trait + svg[m.end():],
            "un texte poussé hors du dessin": svg[:m.start()] + pousse(-3e4) + svg[m.end():]}


def rapetisser(svg, k):
    i = svg.index('<svg class="dx-e')
    return svg[:i] + re.sub(r'font-size="([\d.]+)"', lambda m: f'font-size="{float(m.group(1)) * k:.3f}"', svg[i:])


def servir_large(svgs):
    """La composition large d'un dessin à trois compositions, seule : elle se lit alors partout."""
    for s in svgs:
        if 'class="dx' in s[:200]:
            l = compositions(s)[0][1].replace('class="dx-l"', "", 1).replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
            if petits(l):
                return l
    return svgs[0]


def sans_une_piece(svg):
    i = svg.index('<svg class="dx-e')
    m = re.search(r'\sdata-sel="([^"]*)"', svg[i:])
    if not m:
        return svg
    return svg[:i] + svg[i:].replace(f' data-sel="{m.group(1)}"', "")


# ---------------------------------------------------------------------- les cas qui ont coûté
def boites(svg, taille=0.0):
    """[(texte, (x0, y0, x1, y1))] de chaque texte droit d'un dessin, les translations de ses groupes comprises — à 0,5 em par signe,
    0,7 em de haut : plus étroites que l'encre, deux boîtes qui se recouvrent sont deux textes qui se touchent."""
    out = []

    def va(e, dx, dy, fs):
        t = e.get("transform") or ""
        if "rotate" in t and not re.search(r"rotate\(0\b", t):
            return
        m = re.search(r"translate\((-?[\d.]+)[ ,]+(-?[\d.]+)\)", t)
        if m:
            dx, dy = dx + float(m.group(1)), dy + float(m.group(2))
        fs = float(e.get("font-size")) if re.match(r"[\d.]+$", e.get("font-size") or "") else fs
        if e.tag.rsplit("}", 1)[-1] == "text":
            txt = "".join(e.itertext()).strip()
            if txt:
                l, x, y = 0.5 * fs * len(txt), dx + float(e.get("x") or 0), dy + float(e.get("y") or 0)
                x0 = {"start": x, "end": x - l}.get(e.get("text-anchor") or "start", x - l / 2)
                out.append((txt, (x0, y - 0.7 * fs, x0 + l, y)))
            return
        for c in e:
            va(c, dx, dy, fs)
    va(BD.arbre(svg), 0.0, 0.0, taille)
    return out


def se_touchent(svg, taille=0.0, garde=lambda t: True):
    b = [(t, r) for t, r in boites(svg, taille) if garde(t)]
    return [f"« {t} » / « {u} »" for i, (t, a) in enumerate(b) for u, c in b[i + 1:]
            if t != u and min(a[2], c[2]) > max(a[0], c[0]) and min(a[3], c[3]) > max(a[1], c[1])]


def poutre_huit_deux():
    """Les textes qui se touchent sur la poutre continue 8 + 2 m chargée partout, à la taille de la feuille de style."""
    from rdm import poutres as P
    sol = P.resoudre("continue", [8.0, 2.0], [{"type": "q", "v": 10.0, "a": 0.0, "b": 10.0}])
    return se_touchent(BPD.dessin(sol, sol.charges, ["q"], None, "mm", 1.0, 2, glisser=False), BPD.CORPS)


def _soudure(config, *efforts):
    _e, vues, refus = ETATS._jouer("soudures", [ETATS.NEUF] + ETATS._mods(("config", config), *efforts))
    if refus:
        raise RuntimeError(refus)
    return next(v["svg"] for v in vues if v["cle"] == "assemblage")


def gousset():
    """La vue de face du gousset sous sa charge d'exemple : « V » sous la flèche, le taux près du point gouvernant.
    (26/12/2026, la suite SUIT : depuis le second audit un gabarit s'ouvre SANS charge — « ◉ 0,0 % » n'est pas un résultat ; la
    charge qu'il portait à l'ouverture, V = 40 kN, est donc saisie ici. Sans elle, ni taux ni nom : le contrôle ne lisait rien.)"""
    return _sans_secours(lambda: se_touchent(_soudure("C4", ("efforts/V", "40"))))


def _sans_secours(juger):
    """``juger()`` sans la passe de secours du kit (``acier/etiquettes.degager``, étape 5 E2 : deux étiquettes qui se touchent sont
    écartées APRÈS COUP, l'une d'elles au bout d'un trait de renvoi). (26/12/2026, la suite SUIT : réunies, les deux mécaniques se
    couvrent — la passe rattrapait le taux remis à sa place fixe, et la mutation ne rougissait plus. C'est le SCHÉMA qui est jugé ici :
    il pose lui-même son taux à une place libre, ``schemas._libre`` ; le dessin fini, lui, est jugé état par état plus haut.)"""
    from acier import etiquettes as ETQ
    passe, ETQ.degager = ETQ.degager, lambda dessin, *_a: dessin
    try:
        return juger()
    finally:
        ETQ.degager = passe


def profile():
    # (26/12/2026, la suite SUIT : Vz = 60 kN et My = 30 kN·m, que le gabarit portait à l'ouverture, sont saisis — il s'ouvre sans charge)
    svg = _soudure("C5", ("efforts/Vz", "60"), ("efforts/My", "30"), ("efforts/N", "-250"), ("efforts/Vy", "35,5"), ("efforts/Mz", "7,125"),
                   ("efforts/T", "1,5"))
    textes = " · ".join(re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text\b[^>]*>(.*?)</text>", svg, re.S))
    voulus = ("Vz = 60 kN", "Vy = 35,5 kN", "N = −250 kN", "My = 30 kN·m", "Mz = 7,125 kN·m", "T = 1,5 kN·m")
    return [v for v in voulus if v not in textes.replace("_", "")] and [textes[:600]]


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
    # (26/12/2026, réunion de l'étape 5 — le lanceur a TROUVÉ : la suite finissait par « 85 OK, 0 KO », que ``lancer_tests.py`` ne lit
    #  pas ; il la comptait ROUGE, « 0 OK, 1 échec », à chaque batterie. Elle finit comme les autres)
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    sys.exit(1 if KO else 0)
