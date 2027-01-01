# -*- coding: utf-8 -*-
"""LES ÉTIQUETTES D'UN DESSIN DU KIT (lot DH, étape 5, E2 ; acier/etiquettes.py) : rangées ENSEMBLE à leur taille finale, dans la
note comme à l'écran, et les symboles à indice composés comme les formules.

Les défauts d'origine (notes du corpus de l'étape 4) : « R = 35 kN » sur « aile horizontale rabattue », « r = 6 » qui cachait la
moitié de « dy = 2 », « T = 25 kN » sur « m = 56 », « AN », « 8×Ø22 » sous la platine ; à l'écran, « b 30 » sur « P », « a 5,6 »
sous un repère. Chaque schéma posait ses étiquettes une à une, sans connaître les autres ni leur taille finale.

Ce que la suite prouve :
  1. les COPIES : la taille, la chute et le plancher d'un indice sont ceux des formules (ndc_pdf/mathx.py) ;
  2. la composition : « h_ef = 100 » s'écrit h, puis ef abaissé, à l'écran et dans la note ; aucun « _ » n'est peint ;
  3. la PASSE, sur des scènes d'essai : une étiquette libre ne bouge pas (à l'écran, le dessin est rendu tel quel) ; deux
     étiquettes qui se touchent se séparent ; rien ne se peint par-dessus un texte ; sans place, la LÉGENDE sous la vue, jamais
     une étiquette perdue ; une étiquette déplacée reste dans son groupe à l'écran (sa cote se survole avec elle) ;
  4. la FAMILLE : les vues de la cornière, du garde-corps, des soudures et de tous les assemblages (chaque type, neuf et ses
     exemples publiés), à l'écran et à l'échelle de la note : AUCUN refus, AUCUN chevauchement ;
  5. MUTATIONS (en mémoire) : la passe éteinte, la recherche de place qui échoue, les symboles laissés bruts — chacune rougit.

    /usr/bin/python3.12 tests/test_etiquettes.py
"""
import copy
import itertools
import json
import os
import re
import sys
import tempfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
os.chdir(RACINE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, RACINE)

from api_web import routeur  # noqa: E402
from acier import etiquettes as ET  # noqa: E402
from acier.assemblages import schemas_peintre as RP  # noqa: E402
from acier.assemblages import schemas_kit as KIT  # noqa: E402
from rdm.placement import largeur_prudente  # noqa: E402

OK, KO = [], []


def chk(nom, bon, info=""):
    (OK if bon else KO).append(nom)
    print(("  OK    " if bon else "  ECHEC ") + nom + ("" if bon or info == "" else f"   [{str(info)[:900]}]"), flush=True)


def dessin(corps, cotes=(), w=400.0, h=200.0, fs=10.0):
    return KIT.Dessin((0.0, 0.0, w, h), list(corps), list(cotes), [], "essai", fs)


def texte(x, y, t, taille=10.0, ancre="start"):
    return KIT._text(["tx"], x, y, t, taille, ancre)


def etiquette(x, y, t, taille=10.0):
    """Une étiquette du kit : son cadre et son texte, dans un groupe posé en (x, y)."""
    w = largeur_prudente(t, taille, True) + 0.5 * taille
    return KIT._group(["dl"], [KIT._rect(["hit"], -w / 2, -1.05 * taille, w, 1.42 * taille), KIT._text([], None, None, t, taille)], x=x, y=y, rot=0)


def textes(prims):
    out = []
    for p in prims:
        if p.get("t") == "text":
            out.append(p["txt"])
        elif p.get("enfants"):
            out += textes(p["enfants"])
    return out


# ================================================================== 1. les copies de la notation
def copies():
    print("== 1. un indice, comme dans les formules")
    src = open("ndc_pdf/mathx.py", encoding="utf-8").read()
    tailles = {(float(a), float(b)) for a, b in re.findall(r"max\(size \* (0\.\d+), (\d\.\d+)\)", src)}
    chutes = {float(a) for a in re.findall(r"y - size \* (0\.\d+), st, ss\)", src)}
    chk("la taille (0,70 du corps, 5,2 pt au moins) et la chute (0,20) d'un indice sont celles de ndc_pdf/mathx.py",
        tailles == {(KIT.INDICE_TAILLE, RP.T_MIN_INDICE)} and chutes == {KIT.INDICE_CHUTE}, (tailles, chutes, KIT.INDICE_TAILLE, RP.T_MIN_INDICE, KIT.INDICE_CHUTE))
    m = [KIT.morceaux_indice(t) for t in ("h_ef = 100", "f_y/γ_M0", "taux σ_éq / σ_adm", "8×Ø22", "N_pl,Rd", "a_b_c")]
    chk("« h_ef = 100 », « f_y/γ_M0 », « σ_éq / σ_adm », « N_pl,Rd » : chaque indice à part, entier ; « 8×Ø22 » d'un seul tenant",
        m[0] == [("h", False), ("ef", True), (" = 100", False)] and [t for t, i in m[1] if i] == ["y", "M0"]
        and [t for t, i in m[2] if i] == ["éq", "adm"] and m[3] == [("8×Ø22", False)] and m[4] == [("N", False), ("pl,Rd", True)], m)


def peints(d):
    """(les textes du SVG, ceux du PDF) d'un dessin, tels que lus."""
    import pymupdf
    from ndc_pdf.kit import Doc
    svg = KIT.vers_svg(d)
    lus = [re.sub(r"<[^>]*>|\u200b", "", t) for t in re.findall(r"<text.*?</text>", svg, re.S)]
    f = tempfile.mktemp(suffix=".pdf")
    doc = Doc(f, (600, 400), title="essai")
    doc.new_page((600, 400))
    RP.peindre(doc, d, 20, 20, 560, 360)
    doc.save()
    spans = [(round(s["size"], 2), s["text"].strip(), s["origin"][1]) for b in pymupdf.open(f)[0].get_text("dict")["blocks"]
             for li in b.get("lines", ()) for s in li["spans"] if s["text"].strip()]
    os.remove(f)
    return svg, lus, spans


def composition():
    print("== 2. les symboles composés, à l'écran et dans la note")
    svg, lus, spans = peints(dessin([texte(50, 60, "h_ef = 100", 20.0)], w=300, h=150, fs=20.0))
    corps = max(t for t, _x, _y in spans)
    ind = [(t, x, y) for t, x, y in spans if x == "ef"]
    chk("« h_ef = 100 » : aucun « _ » peint ; l'indice à 0,70 du corps, plus bas, dans le SVG et dans le PDF",
        lus == ["hef = 100"] and 'font-size="14"' in svg and ind and abs(ind[0][0] / corps - 0.70) < 0.02
        and ind[0][2] > min(y for _t, _x, y in spans) + 1.0, (lus, spans))


# ================================================================== 3. la passe
def passe():
    print("== 3. la passe, sur des scènes d'essai")
    pt = 0.7
    libre = dessin([etiquette(80, 60, "b 30"), etiquette(250, 60, "P"), texte(60, 150, "voile")])
    chk("des étiquettes qui ne se touchent pas : à l'écran, le dessin est rendu TEL QUEL ; dans la note, aucune ne bouge",
        ET.degager(libre, largeur_prudente, pt) is libre and not ET.disposer(libre, largeur_prudente, pt)[1].deplacees)
    deux = dessin([KIT._group(["dm"], [KIT._path(["dln"], [[(60, 70), (160, 70)]]), etiquette(100, 60, "b 30")])], [etiquette(108, 62, "P")])
    d, bilan = ET.disposer(deux, largeur_prudente, pt)
    chk("deux étiquettes l'une sur l'autre : la passe en déplace UNE, elles ne se touchent plus, dans la vue",
        ET.chevauchements(deux, largeur_prudente, pt) and len(bilan.deplacees) == 1 and not bilan.refus
        and not ET.chevauchements(d, largeur_prudente, pt) and not ET.hors_de_la_vue(d, largeur_prudente), bilan)
    e = ET.degager(deux, largeur_prudente, pt)
    chk("à l'écran, l'étiquette déplacée reste dans son groupe, à son rang (la cote et sa valeur se survolent ensemble)",
        not ET.chevauchements(e, largeur_prudente, pt) and [p.get("cls") for p in e.corps] == [["dm"]] and textes(e.corps) == ["b 30"]
        and textes(e.cotes)[:1] == ["P"], (e.corps, e.cotes))
    plaque = KIT._poly(["ps"], [(20, 20), (380, 20), (380, 180), (20, 180)])
    d = ET.ranger(dessin([etiquette(100, 60, "8×Ø22"), plaque]), largeur_prudente, pt)
    rangs = [("t" if textes([p]) else "f") for p in list(d.corps) + list(d.cotes)]
    chk("une pièce peinte après une étiquette ne la couvre plus : les formes d'abord, les textes ensuite", "".join(rangs) == "ft", rangs)
    plein = dessin([texte(5, 12 + 12 * i, "aile horizontale rabattue " * 2, 10.0) for i in range(16)] + [etiquette(200, 100, "R = 35,00 kN")], w=400, h=200)
    d, bilan = ET.disposer(plein, largeur_prudente, pt)
    chk("sans place, la LÉGENDE : l'étiquette s'écrit sous la vue, que la vue agrandie contient ; aucune ne se perd",
        "R = 35,00 kN" in bilan.refus and "R = 35,00 kN" in " ".join(textes(d.cotes)) and d.viewbox[3] > plein.viewbox[3]
        and not ET.hors_de_la_vue(d, largeur_prudente), (bilan.refus[:3], d.viewbox))
    petit = ET.ranger(dessin([texte(50, 60, "voile", 4.0)]), largeur_prudente, pt, taille_min=9.0)
    chk("aucun texte sous la taille demandée (« voile », 4 → 9)", min(p["size"] for p in petit.corps + petit.cotes if p.get("t") == "text") == 9.0)


# ================================================================== 4. la famille
def requetes():
    """[(module, requête)] : chaque type d'assemblage, neuf et ses exemples publiés ; les parcours de la cornière et des
    soudures ; un garde-corps sur treize des 240 que font ses types, formes, cumuls, fixations et méthodes."""
    from api_web import assemblages as A, corniere as CO, garde_corps as GC, soudures as SO
    out = []
    for cfg in A.CONFIGS:
        for ex in [None] + [i for i, _lab, _d in A.exemples(A.CONFIGS[cfg])][:4]:
            e = {"version": 1, "assemblages": [A.nouvel_assemblage(cfg, "A1")], "actif": 0}
            if ex is not None:
                assert A.modifier(e, ["exemple"], ex) is None, (cfg, ex)
            out.append(("assemblages", {"action": "calculer", "etat": e}))
    for M, nom in ((CO, "corniere"), (SO, "soudures")):
        out += [(nom, dict(r, etat=r.get("etat") or M.nouvel_etat())) for r in [{"action": "calculer"}] + list(M.PARCOURS)
                if r["action"] in ("calculer", "modifier", "choisir")]
    chemins = (["type"], ["geometrie", "forme"], ["charges", "cumul"], ["fixation", "type"], ["methode", "mode"])
    tous = itertools.product(("barreaudage", "lisses", "panneau", "main_courante", "murale"), ("droite", "L", "U"), (False, True),
                             ("platine", "laterale", "soudee", "scellee"), ("els", "eurocode"))
    for choix in list(tous)[::13]:
        e = GC.nouvel_etat()
        for chemin, v in zip(chemins, choix):
            assert GC.modifier(e, chemin, v) is None, (chemin, v)
        out.append(("garde_corps", {"action": "calculer", "etat": GC.normaliser(e)}))
    return out


def scenes():
    """Les scènes que l'écran peint pour ces états (ce que reçoit ``degager``), sans doublon."""
    vues, vrai = {}, ET.degager

    def espion(d, largeur, pt):
        vues.setdefault(repr((d.viewbox, d.corps, d.cotes)), d)
        return vrai(d, largeur, pt)
    ET.degager = espion
    try:
        for module, q in requetes():
            r = json.loads(routeur.traiter(json.dumps(dict(copy.deepcopy(q), module=module), default=str)))
            assert r.get("ok"), (module, q["action"], r.get("erreur"))
    finally:
        ET.degager = vrai
    return list(vues.values())


def mesurer(liste):
    """(vues qui se touchent avant, à l'écran après, dans la note après, refus) — la note : textes à 7 pt, à la largeur de Carlito."""
    avant, ecran, note, refus = [], [], [], []
    for d in liste:
        pt = KIT.TEXTE_ECRAN / d.fs
        nom = d.aria[:40]
        if ET.chevauchements(d, largeur_prudente, pt):
            avant.append(nom)
        if ET.chevauchements(ET.degager(d, largeur_prudente, pt), largeur_prudente, pt):
            ecran.append(nom)
        s = 7.0 / d.fs
        r, bilan = ET.disposer(d, RP.largeur_note(s), s, ajuster=True)
        refus += [(nom, t) for t in bilan.refus]
        if ET.chevauchements(r, RP.largeur_note(s), s):
            note.append(nom)
    return avant, ecran, note, refus


def main():
    copies()
    composition()
    passe()
    print("== 4. la famille : les vues des quatre modules, à l'écran et à l'échelle de la note")
    liste = scenes()
    avant, ecran, note, refus = mesurer(liste)
    chk(f"{len(liste)} vues ({len(avant)} où deux étiquettes se touchaient) : aucun chevauchement à l'écran ni dans la note, aucun refus",
        len(liste) > 100 and avant and not ecran and not note and not refus, (len(liste), ecran[:3], note[:3], refus[:3]))
    bruts = [t for d in liste for t in re.findall(r"<text.*?</text>", KIT.vers_svg(d), re.S) if re.search(r"[A-Za-zα-ωΑ-Ω]_[A-Za-z0-9]", re.sub(r"<[^>]*>", "", t))]
    chk("aucune étiquette n'écrit un « lettre_indice » brut", not bruts, bruts[:3])
    print("== 5. mutations")
    v = ET.chevauchements
    ET.chevauchements = lambda *a: []
    e2 = [ET.degager(d, largeur_prudente, KIT.TEXTE_ECRAN / d.fs) for d in liste]
    ET.chevauchements = v
    chk("la passe de l'écran éteinte : des étiquettes se touchent", sum(bool(v(d, largeur_prudente, KIT.TEXTE_ECRAN / d.fs)) for d in e2) == len(avant))
    c = ET._chercher
    ET._chercher = lambda *a, **k: None
    m = mesurer(liste)
    ET._chercher = c
    chk("la recherche de place qui échoue : des refus, tous en légende", bool(m[3]), m[3][:3])
    mi = KIT.morceaux_indice
    KIT.morceaux_indice = lambda t: [(str(t), False)]
    chk("les symboles laissés bruts : « h_ef » se lit", "h_ef" in KIT.vers_svg(dessin([texte(50, 60, "h_ef = 100")])))
    KIT.morceaux_indice = mi
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
