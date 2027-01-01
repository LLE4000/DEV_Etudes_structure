# -*- coding: utf-8 -*-
"""Capacité portante des planchers : LES ÉTIQUETTES DU PLAN (lot DH, étape 5, E2 ; plancher/charges/dessin.py, classe
``_Etiquettes``).

Les défauts d'origine (notes du corpus de l'étape 4 ; écran, au pixel) : « F1 · 4,0 kN/m » sous le fond d'un plateau,
« HEB 140 » sous « P2 · 50 kN », « E1 · Télescopique… » sous « T1 · 40 kN », les noms de charges voisines l'un sur l'autre,
« flexion » hors de la feuille à 14,5 m de portée, un taux sous la fourche d'un engin, et des textes à 2,7 pt sur la note.

Ce que la suite prouve, sur les états du parcours du module et trois états durs (huit charges presque au même point, seize
éléments sur 14,5 m, un élément sur 2 m), à l'écran et à la taille de la note :
  1. aucune étiquette sans place (``REFUS``), aucune sur une autre, aucune hors de la feuille ;
  2. chaque appui, charge, filière et engin a son nom sur le plan ;
  3. à toute largeur de colonne, le plan se compose avec des textes lisibles (le gabarit A3, ``acier/note_a3/dessins.tailler`` : 7 pt) ;
  4. MUTATION (en mémoire) : la règle de place éteinte (chaque étiquette à sa première place) rougit.
  5. (27/12/2026) la cote de portée garde de l'air au-dessus de ses capitales ; le bandeau du balayage et le plan dessous se composent
     pour leur place RÉELLE (la feuille moins les marges de « .chp-vue » : copie nommée de la feuille de style) — une MUTATION chacun.

    /usr/bin/python3.12 tests/test_plancher_charges_dessin.py
"""
import copy
import json
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)

import compositions_dessin as CD  # noqa: E402
from acier.note_a3.dessins import tailler  # noqa: E402
from acier.note_a3.feuille import L_GAUCHE, PAD  # noqa: E402
from api_web import dessin_formats as DF  # noqa: E402
from api_web import dessin_plancher as DPL  # noqa: E402
from api_web import plancher as PLW  # noqa: E402
from api_web import routeur  # noqa: E402
from plancher.charges import dessin as DS  # noqa: E402
from plancher.charges import note_a3_vues as VU  # noqa: E402
from rdm import placement as PL  # noqa: E402

OK, KO = [], []


def chk(nom, bon, info=""):
    (OK if bon else KO).append(nom)
    print(("  OK    " if bon else "  ECHEC ") + nom + ("" if bon or info == "" else f"   [{str(info)[:900]}]"), flush=True)


# les textes droits du plan (``dessin._texte``) et sa cote de gauche, qui se lit de bas en haut
TEXTE = re.compile(r'<text x="([-\d.]+)" y="([-\d.]+)" font-size="([\d.]+)" fill="[^"]*" text-anchor="(\w+)" font-weight="(\d+)"[^>]*>([^<]+)</text>')
TOURNE = re.compile(r'<text transform="translate\(([-\d.]+) ([-\d.]+)\) rotate\(-90\)" font-size="([\d.]+)" fill="[^"]*" text-anchor="middle">([^<]+)</text>')


def boites(svg):
    B = [(t, float(fs), PL.boite(float(x), float(y), t, float(fs), a, PL.largeur_prudente, int(w) >= 600))
         for x, y, fs, a, w, t in TEXTE.findall(svg)]
    for x, y, fs, t in TOURNE.findall(svg):
        b = PL.boite(0.0, 0.0, t, float(fs), "middle", PL.largeur_prudente)
        B.append((t, float(fs), PL.Boite(float(x) + b.y0, float(y) - b.x1, float(x) + b.y1, float(y) - b.x0)))
    return B


def fautes(svg, pt=DS._Etiquettes.PT):
    """Les textes qui se touchent (la règle commune, à l'échelle ``pt``), et ceux qui sortent de la feuille."""
    B = boites(svg)
    x0, y0, larg, h = (float(x) for x in re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    droite, haut = x0 + larg, y0 + h
    # (deux lignes d'un même nom replié : même corps, même axe, l'une sous l'autre au pas du texte)
    suite = lambda a, b: a[1] == b[1] and abs(a[2].x0 + a[2].x1 - b[2].x0 - b[2].x1) < 3 and abs(b[2].y0 - a[2].y0 - 1.15 * a[1]) < 2  # noqa: E731
    out = [(a[0], b[0]) for i, a in enumerate(B) for b in B[i + 1:] if PL.gene(a[2], a[1], b[2], b[1], pt) and not suite(a, b)]
    return out + [(t, "hors de la feuille") for t, fs, b in B if b.x0 < x0 - 0.15 * fs or b.x1 > droite or b.y1 > haut or b.y0 < y0 - 0.15 * fs]


def durs():
    """Trois états que l'écran accepte et que l'usage fait rarement."""
    a, b, c = PLW.nouvel_etat(), PLW.nouvel_etat(), PLW.nouvel_etat()
    n = 0
    for sorte, champs in (("ponctuel", (("x", "3,5"), ("y", "4,7"), ("P", "125,375"))), ("ponctuel", (("x", "3,625"), ("y", "4,8"), ("P", "88,5"))),
                          ("ponctuel", (("x", "3,6"), ("y", "4,8"))), ("ponctuel", (("x", "3,6"), ("y", "4,8"))),
                          ("lineaire", (("x", "3,6"), ("y", "4,8"), ("p", "10"))), ("lineaire", (("x", "3,6"), ("y", "4,8"), ("p", "10"))),
                          ("surfacique", (("x0", "2,4"), ("y0", "4,2"), ("q", "15"))), ("surfacique", (("x0", "2,4"), ("y0", "4,2"), ("q", "15")))):
        PLW._faire(a, (["charges", "+"], sorte), *[(["charges", n, k], v) for k, v in champs])
        n += 1
    PLW._faire(b, (["plancher", "L"], "14,5"), (["plancher", "hourdis", "n_elements"], "16"))
    PLW._faire(c, (["plancher", "L"], "2"), (["plancher", "hourdis", "n_elements"], "1"))
    return [a, b, c]


def contextes():
    """(écran, note) : les contextes de dessin des états du parcours, dans les deux sens, et des états durs — ceux que l'écran
    dessine, et ceux que la note compose, à la taille finale qu'elle leur donne (sa place dans la page)."""
    etats = [r["etat"] for r in PLW.PARCOURS if r.get("action") == "calculer"] + durs()
    ecran, note, vus, vrai = [], [], [], DS.plan

    def espion(ctx):
        vus.append(copy.deepcopy(ctx))
        return vrai(ctx)
    DS.plan = espion
    try:
        for e in etats:
            for sens in (1, 2):
                e = copy.deepcopy(e)
                e["cas"][e.get("actif", 0)]["plancher"]["sens"] = sens
                vus.clear()
                r = json.loads(routeur.traiter(json.dumps({"module": "plancher", "action": "calculer", "etat": e})))
                assert r.get("ok"), r.get("erreur")
                ecran += vus[-1:]
                vus.clear()
                try:
                    assert PLW.telecharger(copy.deepcopy(e), "note_pdf", {"nom": "Essai"})
                except ValueError:                       # (un cas que le moteur refuse : pas de note)
                    continue
                note += vus[-1:]
    finally:
        DS.plan = vrai
    return ecran, note


def balayer(ecran, note):
    """(fautes, refus, noms absents) des plans composés à l'écran et dans la note."""
    DS.REFUS.clear()
    ko, absents = {}, []
    for quoi, ctxs in (("écran", ecran), ("note", note)):
        for i, ctx in enumerate(ctxs):
            svg = DS.plan(ctx)[0]
            x = fautes(svg)
            if x:
                ko[f"{quoi} {i}"] = x[:3]
            lus = " | ".join(t for t, _f, _b in boites(svg))
            noms = [ap["nom"] for en in ctx.get("engins", []) for ap in en["empreintes"]] + [c["ref"] for c in ctx.get("charges", [])]
            absents += [n for n in noms if not re.search(rf"(^| \| ){re.escape(n)} · ", lus)]
            absents += [n for n in [f["nom"] for f in ctx.get("filieres", [])] + [en["ref"] for en in ctx.get("engins", [])] if n not in lus]
    return ko, list(DS.REFUS), sorted(set(absents))


def main():
    ecran, note = contextes()
    ko, refus, absents = balayer(ecran, note)
    n = sum(len(c.get("charges", [])) + sum(len(e["empreintes"]) for e in c.get("engins", [])) for c in ecran)
    chk(f"{len(ecran)} plans d'écran et {len(note)} plans de note, à leur taille ({n} appuis et charges) : aucune étiquette sans place, aucune "
        "sur une autre, aucune hors de la feuille", len(ecran) >= 14 and len(note) >= 14 and not ko and not refus, (ko, refus[:4]))
    chk("la note compose ses plans à sa taille (ctx[« texte »]), jamais à celle de l'écran", all(c.get("texte", 0) > 0 for c in note),
        [c.get("texte") for c in note][:6])
    chk("chaque appui, charge, filière et engin a son nom sur le plan", not absents, absents[:8])
    svg = DS.plan(next(c for c in ecran if c["L"] == 14.5 and c.get("sens", 1) == 1))[0]
    chk("14,5 m, seize éléments : « flexion » entière à droite des taux", sum(t == "flexion" for t, _f, _b in boites(svg)) == 16, svg[:200])
    # (la portée se saisit au clic : sa zone, invisible, suit son texte — à la taille du téléphone, elle restait à la place du PC)
    zone = re.compile(r'data-key="L".*?<rect x="[-\d.]+" y="([-\d.]+)" width="[\d.]+" height="([\d.]+)"[^>]*/><text x="[-\d.]+" y="([-\d.]+)" font-size="([\d.]+)"', re.S)
    loin, vues = [], 0
    for ctx in (c for c in ecran if c.get("sens", 1) == 1):
        for t in (0.0, 400.0, 900.0):
            for y, h, base, fs in ([float(x) for x in m] for m in zone.findall(DS.plan({**ctx, "texte": t})[0])):
                vues += 1
                loin += [(t, y, h, base, fs)] if not (y <= base - 0.72 * fs and base <= y + h) else []
    chk(f"la zone où la portée se saisit couvre la hauteur de son texte, à toute taille ({vues} plans)", vues >= 20 and not loin, loin[:4])
    petits, ko, n = [], {}, 0
    for quoi, ctxs in (("écran", ecran), ("note", note)):
        for i, ctx in enumerate(ctxs):
            for w, h in ((L_GAUCHE - 2 * PAD, 420.0), (275.0, 345.0), (275.0, 1e6)):
                pose = tailler([VU.plan(ctx)], VU.DESSINATEUR, w, h)
                s, e = pose.dessins[0].svg, VU.DESSINATEUR.echelle(pose.dessins[0], w, pose.hauteurs[0])
                petits += [(quoi, i, w, t, round(f * e, 2)) for t, f, _b in boites(s) if f * e < 6.0]
                x, n = fautes(s, e), n + 1
                if x:
                    ko[f"{quoi} {i} · {w:.0f}×{h:.0f}"] = x[:3]
    chk(f"{n} plans à la colonne de la note A3 (300 pt) et à l'échelle du téléphone (275 pt pour 7 pt : 354 px pour 9 px), hauteur comptée ou libre : aucun texte sous "
        "6 pt, aucun sur un autre, aucun hors de la feuille — la cote de gauche comprise", not petits and not ko, (petits[:4], dict(list(ko.items())[:6])))
    place = DS._Etiquettes._place
    DS._Etiquettes._place = lambda self, fs, w, h, places, rayon: places[0]
    ko, _r, _a = balayer(ecran, note)
    DS._Etiquettes._place = place
    chk("MUTATION : la règle de place éteinte (chaque étiquette à sa première place) rougit", len(ko) >= 3, list(ko)[:4])
    # ---- (27/12/2026, réunion de l'étape 5) la cote de portée a de l'air au-dessus d'elle ; le balayage se compose pour sa place RÉELLE
    cote = re.compile(r'<text x="[-\d.]+" y="([-\d.]+)" font-size="([\d.]+)"[^>]*>L = [^<]*</text>')

    def sans_air(ctxs):
        """[(taille demandée, corps, air en corps)] des cotes « L = … m » dont les capitales (0,73 du corps) sont à moins d'un dixième
        de corps du haut de la feuille."""
        ko = []
        for ctx in ctxs:
            for t in (0.0, 400.0, 900.0):
                svg = DS.plan({**ctx, "texte": t})[0]
                haut = float(re.search(r'viewBox="[-\d.]+ ([-\d.]+) ', svg).group(1))
                ko += [(t, fs, round((y - 0.73 * fs - haut) / fs, 3)) for y, fs in ((float(a), float(b)) for a, b in cote.findall(svg))
                       if y - 0.73 * fs - haut < 0.1 * fs]
        return ko
    ko, lues = sans_air(ecran), sum(len(cote.findall(DS.plan(c)[0])) for c in ecran)
    # (la portée se cote en haut quand les éléments portent dans le sens 1 : la moitié des plans)
    chk(f"la cote de portée garde un dixième de corps d'air au-dessus de ses capitales, à trois tailles ({lues} plans)", lues >= 7 and not ko, ko[:4])
    air, DS.AIR_HAUT = DS.AIR_HAUT, 0.75
    try:
        ko = sans_air(ecran)
    finally:
        DS.AIR_HAUT = air
    chk("MUTATION : l'air d'avant (0,75 du corps : 0,02 au-dessus des capitales) rougit", bool(ko), ko[:3])

    css = open(os.path.join(RACINE, "site", "web", "css", "modules", "plancher.css"), encoding="utf-8").read()
    m = re.search(r"\.sheet \.draw > \.chp-vue \{[^}]*padding:\s*[\d.]+px ([\d.]+)px [\d.]+px;", css)
    marge = 2 * float(m.group(1)) if m else None
    chk("copie NOMMÉE : MARGE_VUE = les deux marges de côté d'une vue composée (« .chp-vue », css/modules/plancher.css)", marge == DPL.MARGE_VUE,
        (marge, DPL.MARGE_VUE))
    # les places RÉELLES : la feuille moins ces marges (le bandeau, de hauteur libre) ; le plan dessous : mesurées, et le téléphone de même
    reelles = {"bandeau": [[(l - (marge or 0), 1e9) for l, _h in places] for places in DF.FEUILLES],
               "plan": [DPL.SOUS_BANDEAU[0], DPL.SOUS_BANDEAU[1], [(l - (marge or 0), h) for l, h in DF.ETROITES]]}

    def petits_du_balayage(etats):
        """(vues lues, [(état, bandeau | plan, composition, px)] des compositions dont un texte fait moins de 9 px à sa place réelle)."""
        ko, n = [], 0
        for i, e in enumerate(etats):
            r = json.loads(routeur.traiter(json.dumps({"module": "plancher", "action": "calculer", "etat": copy.deepcopy(e)})))
            for v in r.get("vues") or []:
                if v["cle"] != "balayage":
                    continue
                n += 1
                h, j, svgs = v["svg"], v["svg"].find("<svg"), []
                while j >= 0:
                    svgs.append(CD.ferme(h[j:]))
                    j = h.find("<svg", j + len(svgs[-1]))
                for quoi, s in zip(("bandeau", "plan"), svgs):
                    for c, morceau in CD.compositions(s).items():
                        px = DF.taille(morceau, reelles[quoi]["lme".index(c)])
                        ko += [(i, quoi, c, round(px, 2))] if px < DF.PETIT - 0.05 else []
        return n, ko
    etats = [r["etat"] for r in PLW.PARCOURS if r.get("action") == "calculer"] + durs()
    n, ko = petits_du_balayage(etats)
    chk(f"le balayage ({n} vues : le bandeau, le plan dessous, leurs trois compositions) : aucun texte sous 9 px à sa place réelle", n >= 3 and not ko, ko[:6])
    marge_vue, DPL.MARGE_VUE = DPL.MARGE_VUE, 0.0
    try:
        _n, ko = petits_du_balayage(etats)
    finally:
        DPL.MARGE_VUE = marge_vue
    chk("MUTATION : le bandeau composé pour la feuille entière (358 px au téléphone, pour 350) rougit", any(q == "bandeau" and c == "e" for _i, q, c, _p in ko), ko[:4])
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
