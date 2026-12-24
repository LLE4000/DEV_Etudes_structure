# -*- coding: utf-8 -*-
"""La vue « FORMULAIRE » de la rubrique Plaques (docs/site/BIBLIOTHEQUE_AUTRES.md § 9.3) : une fiche par préréglage de
bords — quatre appuis, quatre encastrements, deux appuis + deux encastrés, trois appuis + un libre, deux encastrés
adjacents — et une fiche de la méthode générale (les autres bords, les cas non calculables, le domaine).

Chaque fiche : le plan de la plaque avec ses QUATRE BORDS NOMMÉS (x = 0, x = a, y = 0, y = b) et ses points de lecture,
et tout de suite après (à côté de lui au PC) les FORMULES — D = E·t³/(12·(1 − ν²)), la normalisation w = α·q·L⁴/D et
M = β·q·L² avec L le petit côté, la contrainte —, le point de lecture, la méthode (série de Navier, de Lévy,
superposition) et sa référence, la TABLE des coefficients α et β selon b/a calculée par le moteur
(rdm/formulaire_plaques.py) ; puis un bloc repliable (les bords, les hypothèses — plaque mince, petites flèches —, la
légende de a, b, t, E, ν, q et des axes : fermé à l'écran, imprimé en entier) ; puis l'exemple numérique du calculateur
(rdm/plaques.calculer) avec ses alertes de domaine. Ce fichier choisit, compose et formate.
"""
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from api_web import biblio_autres as A
from api_web import biblio_formulaire as FO
from api_web import biblio_plaques as BPL
from api_web import commun as C
from rdm import formulaire_plaques as FPL
from rdm import plaques as PL

n, r, m = A.n, A.r, A.m
EXEMPLE = {"a": 2.0, "b": 1.5, "t": 10.0, "q": 5.0, "mat": "acier"}
FICHES = FPL.CODES + ("generale",)
NOM_COURT = {"A": "appui simple", "E": "encastré", "L": "libre"}


# ================================================================================================ les dessins
def picto(code: str) -> str:
    """Le pictogramme d'un préréglage (64 × 44) : la plaque et le symbole de chaque bord."""
    x0, x1, y0, y1 = 10.0, 54.0, 6.0, 38.0
    s = f'<rect class="fo-pl" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>'
    traits = {"x0": (x0, y0, x0, y1), "xa": (x1, y0, x1, y1), "y0": (x0, y1, x1, y1), "yb": (x0, y0, x1, y0)}
    for cote, typ in zip(PL.COTES, code):
        u0, v0, u1, v1 = traits[cote]
        cls = {"A": "fo-ba", "E": "fo-be", "L": "fo-bl"}[typ]
        s += f'<path class="{cls}" d="M{u0} {v0}L{u1} {v1}"/>'
    return f'<svg class="fo-pic fo-pic-p" viewBox="0 0 64 44" aria-hidden="true">{s}</svg>'


@lru_cache(maxsize=8)
def _exemple(code: str) -> Tuple:
    """L'exemple de la fiche (le calculateur, avec ses paramètres) : (o, résultat) — gardé : il ne change pas."""
    _L, o = BPL.lire(dict(EXEMPLE, **dict(zip((c[1] for c in BPL.COTES), code))))
    return o, BPL.calculer(o)


def sel_calcul(code: str) -> Dict:
    """Les paramètres du calculateur pour l'exemple de la fiche : la plaque, la charge, l'acier et les quatre bords."""
    p = dict(EXEMPLE, vue="calculer", g="w", classe=None, E=None, nu=None)
    p.update(dict(zip((c[1] for c in BPL.COTES), code)))
    return p


# ================================================================================================ les fiches
def _choix(fiche: str) -> str:
    opts = [({"fiche": k}, picto(k), FPL.PRESETS[k]["court"], "", k == fiche) for k in FPL.CODES]
    opts.append(({"fiche": "generale"}, picto("AELA"), "Autres bords", "méthode, cas non calculables", fiche == "generale"))
    return FO.choix([FO.etape(1, "Bords de la plaque", opts)],
                    "Gauche x = 0, droit x = a, bas y = 0, haut y = b. Trait fin : appui simple ; trait épais : encastré ; pointillé : libre.")


def _donnees(o: Dict) -> List[Tuple[str, str, str]]:
    return [("a", "côté selon x (gauche x = 0, droite x = a)", "m"), ("b", "côté selon y (bas y = 0, haut y = b)", "m"),
            ("t", "épaisseur constante", "mm"), ("E", "module d'élasticité du matériau", "MPa"), ("ν", "coefficient de Poisson (du matériau)", "—"),
            ("q", "charge uniforme sur toute la plaque, vers le bas", "kN/m²"), ("D", "rigidité de flexion de la plaque", "kN·m"),
            ("L", "le PETIT côté, min(a ; b) : la dimension de référence", "m"), ("α, β", "coefficients de flèche et de moment (sans dimension)", "—"),
            ("M_x, M_y", "moments par mètre de largeur, fléchissant les fibres parallèles à x et à y", "kN·m/m"), ("M_xy", "moment de torsion par mètre de largeur", "kN·m/m"),
            ("x, y", "coordonnées depuis le coin bas gauche", "m")]


def _bords_txt(code: str) -> List[str]:
    return [f"{FPL.COTES_NOMS[c][1]} ({FPL.COTES_NOMS[c][0]}) : {NOM_COURT[t]}" for c, t in zip(PL.COTES, code)]


def _table(code: str) -> str:
    cols = FPL.PRESETS[code]["colonnes"]
    tete = "<tr><th>b/a</th>" + "".join(f'<th>{m(FPL.NOMS_COLONNES[k][0])}<span>{FPL.NOMS_COLONNES[k][1]}</span></th>' for k in cols) + "</tr>"
    corps = ""
    for li in FPL.table(code):
        cases = ""
        for k in cols:
            if k == "pos":
                cases += f'<td>{r(li["x_w"] / 1.0, 3)} ; {r(li["y_w"] / li["rapport"], 3)}</td>'
            else:
                cases += f'<td>{r(li[k], 5)}</td>'
        on = abs(li["rapport"] - EXEMPLE["b"] / EXEMPLE["a"]) < 1e-9
        corps += f'<tr{" class=" + chr(34) + "on" + chr(34) if on else ""}><th>{C.nb(li["rapport"], 2)}</th>{cases}</tr>'
    return (f'<div class="fo-tab-c"><table class="fo-tab fo-tab-p"><thead>{tete}</thead><tbody>{corps}</tbody></table></div>'
            f'<p class="rdm-aide">a selon x, b selon y ; ν = 0,3 ; L = min(a ; b). Ligne en gras : le rapport de l\'exemple ci-dessous '
            f'(b/a = 0,75). Valeurs calculées par le moteur — les séries du calculateur ; comparées aux tableaux publiés dans les tests '
            f'({C.esc(FPL.PRESETS[code]["reference"])}). Domaine du moteur : 0,1 ≤ a/b ≤ 10.</p>')


def _methode(cle: str, reference: str) -> str:
    titre, lignes = FPL.METHODES[cle]
    return f'<h4>{titre}</h4><ul class="fo-m">{"".join(f"<li>{m(x)}</li>" for x in lignes)}</ul><p class="rdm-aide">Référence : {C.esc(reference)}.</p>'


def _tete(fiche: str, titre: str, sous: str, code_calcul: str) -> str:
    return FO.entete(titre, sous, sel_calcul(code_calcul), FO.lien("plaques", fiche=fiche),
                     "La plaque, la charge, l'acier et les bords de l'exemple : la saisie en cours est remplacée")


def _cadre(fiche: str, titre: str, corps: str, hyp: List[str]) -> str:
    entete = A.entete_impression(f"Plaques rectangulaires · {titre}", "charge uniforme, plaque mince", hyp)
    return f'<div class="rdm rdm-fo rdm-fo-p">{entete}{_choix(fiche)}<article class="fo-fiche" data-fiche="{fiche}">{corps}</article></div>'


def _avertissements(res: Dict, o: Dict) -> List[str]:
    av = []
    if "grande_fleche" in res["avertissements"]:
        av.append(f"La flèche dépasse t/2 = {r(o['t'] / 2, 1)} mm : hors du domaine des petites flèches, l'effet de membrane raidit la plaque — la flèche affichée est majorée.")
    if "epaisse" in res["avertissements"]:
        av.append(f"Plaque épaisse (t > L/10 = {r(res['L'] * 100, 0)} mm) : la théorie des plaques minces néglige la déformation d'effort tranchant.")
    return av


def fiche_preset(code: str) -> Tuple[str, Dict]:
    pr = FPL.PRESETS[code]
    o, res = _exemple(code)
    corps = _tete(code, f"Plaque rectangulaire · {pr['titre'].lower()}", "charge uniforme q · plaque mince de Kirchhoff-Love, petites flèches", code)
    hyps = ["Plaque mince d'épaisseur constante (t ≤ L/10 environ), matériau élastique linéaire isotrope (Kirchhoff-Love).",
            "Petites flèches : w ≤ t/2 environ (au-delà, l'effet de membrane raidit la plaque : la flèche calculée est majorée).",
            "Charge uniforme q sur toute la plaque, perpendiculaire à son plan.",
            "Appui simple : w = 0, rotation libre, coins maintenus ; encastrement : w = 0 et rotation nulle ; bord libre : ni moment ni réaction."]
    # les FORMULES d'abord, à côté du plan au PC : rigidité, normalisation, contrainte ; le point de lecture ; la méthode ;
    # la table des coefficients (toute la largeur) ; puis les bords, les hypothèses et la légende, repliés
    formules = FO.formules([FO.formule("D", "E·t³/(12·(1 − ν²))", "kN·m", "rigidité de flexion (E en kPa, t en m)"),
                            FO.formule("L", "min(a ; b)", "m", "la dimension de référence : le petit côté"),
                            FO.formule("w_max", "α·q·L⁴/D", "m", "flèche maximale (α : table ci-dessous)"),
                            FO.formule("M", "β·q·L²", "kN·m/m", "moment par mètre de largeur (β : table ci-dessous)"),
                            FO.formule("M_max", "(M_x + M_y)/2 ± √(((M_x − M_y)/2)² + M_xy²)", "kN·m/m", "plus grand moment principal"),
                            FO.formule("σ_max", "6·M_max/t²", "MPa", "contrainte de flexion aux fibres extrêmes (élastique)")]
                           + ([FO.formule("R", "2·|M_xy|", "kN", "force de coin")] if "coin" in pr else []))
    sections = FO.section("Rigidité, normalisation, contrainte", formules, "fo-gen")
    sections += FO.section("Point de lecture", f'<p class="fo-lec">{m(pr["lecture"])}</p>', "fo-gen")
    sections += FO.section("Méthode et référence", _methode(pr["methode"], pr["reference"])
                           + (_methode("levy", "Timoshenko & Woinowsky-Krieger, § 30") if pr["methode"] == "navier" else ""), "fo-gen")
    sections += FO.section("Coefficients α et β selon le rapport des côtés", _table(code), "fo-coef")
    figure = (f'<figure class="rdm-dessin fo-dessin">{BPL.dessin(o, res, interactif=False)}'
              f'<figcaption class="rdm-aide">Exemple : a = {r(o["a"])} m, b = {r(o["b"])} m. Points : flèche maximale (mm) ; moments d\'encastrement '
              f'(kN·m/m). Croix : le centre, quand le maximum est ailleurs.</figcaption></figure>')
    corps += FO.flux(figure, sections)
    corps += FO.repli("Conditions de bord, hypothèses du modèle, légende",
                      f'<div class="fo-cols">{FO.puces("Conditions de bord", _bords_txt(code))}{FO.puces("Hypothèses du modèle", hyps)}'
                      f'{FO.legende(_donnees(o))}</div>')
    # l'exemple : la feuille du calculateur (formule, valeurs, résultat), ses alertes de domaine
    av = _avertissements(res, o)
    alertes = "".join(f'<div class="bib-av">{C.icon("triangle-alert")}<span>{x}</span></div>' for x in av)
    corps += FO.section("Exemple numérique", f'<p class="fo-exd">Acier : E = {C.fr(o["E"], 0)} MPa, ν = {r(o["nu"], 2)} · a = {r(o["a"])} m, b = {r(o["b"])} m, '
                        f't = {r(o["t"], 0)} mm, q = {r(o["q"])} kN/m² · {C.esc(BPL.METHODES[res["methode"]][0])}</p>{alertes}'
                        f'{A.feuille(BPL._feuille(res, o))}', "fo-ex")
    wm = res["w_max"]
    bande = {"valeur": r(wm["valeur"] * 1000), "unite": "mm", "sym": "w_max", "nom": "flèche maximale de l'exemple — α·q·L⁴/D",
             "phrase": f"a = {r(o['a'])} m, b = {r(o['b'])} m, t = {r(o['t'], 0)} mm, acier, q = {r(o['q'])} kN/m² · en x = {r(wm['x'])} m, "
                       f"y = {r(wm['y'])} m · α = {r(wm['alpha'], 5)}", "avert": av}
    hyp = [pr["titre"], f"Exemple : {r(o['a'])} × {r(o['b'])} m, t = {r(o['t'], 0)} mm, acier, q = {r(o['q'])} kN/m²."]
    return _cadre(code, pr["titre"], corps, hyp), bande


def fiche_generale() -> Tuple[str, Dict]:
    corps = _tete("generale", "Plaques rectangulaires · méthode générale et cas non calculables",
                  "toute combinaison de bords appuyés, encastrés ou libres · charge uniforme", "AAAA")
    o, res = _exemple("AAAA")
    nb = {"levy": 0, "superposition": 0, "refus": 0}
    for i in range(81):
        code = "".join("AEL"[(i // 3 ** k) % 3] for k in range(4))
        try:
            nb[PL.classer(FPL.bords_de(code))] += 1
        except PL.NonPrisEnCharge:
            nb["refus"] += 1
    choix = (f'<ul class="fo-m"><li><b>Deux bords opposés simplement appuyés</b> (les deux autres appuyés, encastrés ou libres) : série de Lévy — '
             f'{nb["levy"]} combinaisons sur 81.</li><li><b>Bords appuyés et encastrés</b>, sans paire opposée appuyée : superposition de Timoshenko — '
             f'{nb["superposition"]} combinaisons.</li><li><b>Un bord libre</b> dont les deux voisins ne sont pas tous deux appuyés : '
             f'<b>non calculable</b> ici — {nb["refus"]} combinaisons, refusées.</li></ul>')
    # les FORMULES communes d'abord (l'équation que chaque méthode résout, la rigidité, les moments, la normalisation)
    sections = FO.section("Équation de la plaque, rigidité, normalisation", FO.formules([
        FO.formule("∇⁴w", "∂⁴w/∂x⁴ + 2·∂⁴w/∂x²∂y² + ∂⁴w/∂y⁴ = q/D", "", "plaque mince de Kirchhoff-Love, petites flèches, charge uniforme q"),
        FO.formule("D", "E·t³/(12·(1 − ν²))", "kN·m", "rigidité de flexion (E en kPa, t en m)"),
        FO.formule("M_x", "−D·(∂²w/∂x² + ν·∂²w/∂y²)", "kN·m/m", "et M_y en échangeant x et y"),
        FO.formule("M_xy", "−D·(1 − ν)·∂²w/∂x∂y", "kN·m/m", "moment de torsion"),
        FO.formule("M_max", "(M_x + M_y)/2 ± √(((M_x − M_y)/2)² + M_xy²)", "kN·m/m", "plus grand moment principal"),
        FO.formule("w_max", "α·q·L⁴/D", "m", "α et M = β·q·L² : tables des fiches, L = min(a ; b)")]), "fo-gen")
    sections += FO.section("Quelle méthode pour quels bords", choix + _methode("levy", "Timoshenko & Woinowsky-Krieger, §§ 30, 41-48")
                          + _methode("superposition", "Timoshenko & Woinowsky-Krieger, §§ 42-45") + _methode("navier", "Timoshenko & Woinowsky-Krieger, § 28"), "fo-gen")
    sections += FO.section("Configurations non calculables", f'<div class="rdm-refus">{C.icon("triangle-alert")}<div><b>Refusées par le calculateur, sans valeur approchée</b>'
                           f'<p>{C.esc(FPL.NON_CALCULABLES)}</p></div></div>', "fo-gen")
    sections += FO.section("Le calcul", '<p>Dans « Calculer », chaque bord se règle un à un (ou d\'un clic sur le dessin) ; le calculateur choisit la '
                           'méthode, contrôle la convergence (la moitié des termes) et, pour quatre appuis, compare Navier et Lévy. Ses alertes de domaine '
                           '(petites flèches, plaque épaisse) restent affichées dans sa bande.</p>', "fo-gen")
    figure = (f'<figure class="rdm-dessin fo-dessin">{BPL.dessin(o, res, interactif=False)}'
              f'<figcaption class="rdm-aide">Les quatre bords : gauche x = 0, droit x = a, bas y = 0, haut y = b ; l\'origine au coin bas gauche.</figcaption></figure>')
    corps += FO.flux(figure, sections)
    corps += FO.repli("Domaine et alertes du calculateur, légende",
                      f'<div class="fo-cols">{FO.puces("Domaine et alertes du calculateur", FPL.LIMITES)}{FO.legende(_donnees(o))}</div>')
    bande = {"valeur": str(nb["refus"]), "unite": "sur 81", "sym": "refus", "nom": "combinaisons de bords non calculables (un bord libre mal tenu)",
             "phrase": f"Lévy : {nb['levy']} · superposition : {nb['superposition']} · refusées : {nb['refus']}", "avert": []}
    return _cadre("generale", "Méthode générale", corps, ["Plaques rectangulaires minces sous charge uniforme : méthodes et limites."]), bande


def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    brut = params if isinstance(params, dict) else {}
    fiche, msg = brut.get("fiche"), None
    if fiche in (None, ""):
        fiche = FPL.FICHE_DEFAUT
    elif fiche not in FICHES:
        msg = f"« fiche » ignorée : « {str(fiche)[:40]} » n'est pas une fiche des plaques"
        fiche = FPL.FICHE_DEFAUT
    tableau, bd = fiche_generale() if fiche == "generale" else fiche_preset(fiche)
    code = fiche if fiche != "generale" else "AAAA"
    autres = f'<button type="button" class="btn"{A.sel(sel_calcul(code))}>{C.icon("calculator")}<span>Ouvrir dans le calculateur</span></button>'
    bande = A.bande(bd["valeur"], bd["unite"], bd["sym"], m(bd["nom"]), bd["phrase"], bd["avert"], autres, "Imprimer la fiche")
    titre = "Plaques rectangulaires"
    nom = FPL.PRESETS[fiche]["titre"] if fiche != "generale" else "Méthode générale"
    return {"titre": f"{titre} · {nom}", "barre": "", "tableau": tableau, "bande": bande,
            "pourquoi": A.volet(titre, "charge uniforme, théorie de Kirchhoff", BPL.VOLET, BPL.SOURCES), "sources": A.sources(*BPL.SOURCES),
            "params": {"fiche": fiche}, "message": msg}
