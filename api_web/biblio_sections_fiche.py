# -*- coding: utf-8 -*-
"""La vue « FORMULAIRE » de la rubrique Sections (docs/site/BIBLIOTHEQUE_AUTRES.md § 8) : la fiche « FORMULES DE
SECTION » — ce que l'éditeur calcule, écrit avant tout chiffre : les intégrales de Green d'une frontière faite de
segments ET d'arcs exacts, l'aire et le centre de gravité, Huygens-Steiner, les axes principaux, les modules et les
rayons de giration ; les formes simples face au moteur ; la torsion (méthode ou raison) ; puis l'exemple de référence
(HEA 200 + plat 220 × 12 posé dessus) en DOCUMENT v2 (rdm/section_exemples « hea_plat »), calculé par le moteur exact
(rdm/section_libre), avec son tableau par zone (Huygens-Steiner) et sa feuille.

L'éditeur (vue « Calculer ») reste l'entrée de la rubrique ; cette fiche se lit et s'imprime sans rien saisir (menu ⋯ de
l'éditeur), et chaque exemple s'ouvre dans l'éditeur (son document dans l'adresse, ``d``). Ce fichier choisit, compose
et formate : les nombres viennent du moteur (R3) ; les phrases de api_web/biblio_sections_phrases.py (R2).
"""
from typing import Dict, Optional

from api_web import biblio_autres as A
from api_web import biblio_formulaire as FO
from api_web import biblio_sections as BS
from api_web import biblio_sections_dessin as DS
from api_web import biblio_sections_phrases as PH
from api_web import commun as C
from rdm import formules as F
from rdm import formulaire_sections as FS
from rdm import section_exemples as EX
from rdm import section_libre as SL

n, r, m = A.n, A.r, A.m
EXEMPLE = "hea_plat"                         # HEA 200 et plat 220 × 12 posé dessus (z = 101 mm)
CADRE = (560.0, 420.0, 12.0)                 # le dessin de la fiche (px) et ses étiquettes
SOURCES = ("Intégrales de Green sur une frontière de segments et d'arcs (exactes : aucun arc n'est discrétisé), théorème de "
           "Huygens-Steiner, axes principaux d'inertie : tout cours de résistance des matériaux (Timoshenko, <i>Résistance des "
           "matériaux</i>, t. 1, annexe).",
           "Profilés : cotes du catalogue de la Bibliothèque Acier, contours reconstruits avec leurs congés en arcs exacts.",
           "Module plastique : axe d'égales aires, section d'un seul matériau (EN 1993-1-1 §6.2.5 pour son emploi).")
VOLET = [("Repère", ["y vers la droite, z vers le haut, l'origine où l'on veut : les positions sont relatives.",
                     "I_y = ∫(z − z_G)² dA : flexion autour de l'axe horizontal ; I_z = ∫(y − y_G)² dA."]),
         ("Domaine", ["Caractéristiques géométriques d'un seul matériau ; aucune classification de section ni voilement local."])]


def sel_exemple(cle: str = EXEMPLE) -> Dict:
    """Ouvrir un exemple dans l'éditeur : son document v2 dans l'adresse."""
    return {"vue": "calculer", "d": BS.encoder(EX.exemple(cle))}


def _formes() -> str:
    """Les formes simples : la formule écrite, évaluée, face au moteur EXACT (le même document v2 que l'éditeur)."""
    docs = {"rectangle": lambda d: {"type": "plat", "b": d["b"], "h": d["h"]},
            "triangle": lambda d: {"type": "contour", "sommets": [[0.0, 0.0], [d["b"], 0.0], [0.0, d["h"]]]},
            "rond": lambda d: {"type": "rond", "d": d["d"]},
            "couronne": lambda d: {"type": "tube", "d": d["D"], "t": (d["D"] - d["d"]) / 2.0}}
    corps = ""
    for nom, forme, d, grandeurs in FS.FORMES:
        res = SL.calculer({"version": 2, "objets": [{"id": 1, "role": "plein", "forme": docs[forme](d)}]})
        lu = {"A": res["A"], "I_y": res["Iy"], "I_z": res["Iz"], "I_yz": res["Iyz"]}
        donnees = " ; ".join(f"{k} = {C.fr(v, 0)}" for k, v in d.items())
        corps += f'<tr class="fo-g"><th colspan="5">{C.esc(nom)} <span>{donnees} mm</span></th></tr>'
        for sym, f in grandeurs:
            val = F.evaluer(f, d)
            ecart = (lu[sym] - val) / val if val else lu[sym]
            corps += (f'<tr><th>{m(sym)}</th><td class="fo-e">{m(f)}</td><td>{r(val, 1)}</td><td>{r(lu[sym], 1)}</td>'
                      f'<td>{r(ecart * 100, 4)} %</td></tr>')
    return (f'<div class="fo-tab-c"><table class="fo-tab fo-tab-g fo-formes"><thead><tr><th>Grandeur</th><th>Formule</th>'
            f'<th>Formule<span>mm², mm⁴</span></th><th>Moteur (Green, arcs exacts)<span>mm², mm⁴</span></th><th>Écart</th></tr></thead>'
            f'<tbody>{corps}</tbody></table></div>'
            '<p class="rdm-aide">Les arcs sont EXACTS (la corde et le segment circulaire en forme fermée) : un disque n\'est pas un '
            'polygone, l\'écart n\'est que celui de l\'arrondi.</p>')


def _tableau(prep: Dict) -> str:
    """Le tableau par zone (sans double comptage) : aire, centre, inerties propres, transferts — sa somme redonne les
    totaux (le tableau du moteur, rdm/section_operations)."""
    res = prep["resultat"]
    lignes = ""
    for op in res.get("operations") or ():
        for c in op.get("copies") or ():
            lignes += (f'<tr><th>{PH.numero(c["objet"], c["copie"])}</th><td>{PH.aire(c["A"], 4)}</td><td>{PH.longueur(c["y"])}</td>'
                       f'<td>{PH.longueur(c["z"])}</td><td>{PH.inertie(c["Iy"], 3)}</td><td>{PH.inertie(c["Iy_transfert"], 3)}</td>'
                       f'<td>{PH.inertie(c["Iz"], 3)}</td><td>{PH.inertie(c["Iz_transfert"], 3)}</td></tr>')
    lignes += (f'<tr class="fo-s"><th>Σ</th><td>{PH.aire(res["A"], 4)}</td><td colspan="2">G ({PH.nombre(res["yG"])} ; {PH.nombre(res["zG"])})</td>'
               f'<td colspan="2">I<sub>y</sub> = {PH.inertie(res["Iy"])}</td><td colspan="2">I<sub>z</sub> = {PH.inertie(res["Iz"])}</td></tr>')
    return ('<div class="fo-tab-c"><table class="fo-tab fo-tab-g"><thead><tr><th>Zone</th><th>A<span>cm²</span></th><th>y<span>mm</span></th>'
            '<th>z<span>mm</span></th><th>I<sub>y,propre</sub><span>cm⁴</span></th><th>A·(z − z<sub>G</sub>)²<span>cm⁴</span></th>'
            '<th>I<sub>z,propre</sub><span>cm⁴</span></th><th>A·(y − y<sub>G</sub>)²<span>cm⁴</span></th></tr></thead>'
            f'<tbody>{lignes}</tbody></table></div>')


def _feuille(prep: Dict) -> list:
    res, v = prep["resultat"], prep["valeurs"]
    haut, bas = res["fibres"]["haut"], res["fibres"]["bas"]
    return [("Aire et centre de gravité", "", [
        A.ligne("A", "aire", "Σ A_i", "", v["A"], "cm²", cle="A"),
        A.ligne("z_G", "centre de gravité", "Σ A_i·z_i / A", "", PH.nombre(res["zG"]), "mm", cle="zG")]),
        ("Inerties (Huygens-Steiner)", "", [
            A.ligne("I_y", "", "Σ (I_y,i + A_i·(z_i − z_G)²)", "", v["Iy"], "cm⁴", on=True, cle="Iy"),
            A.ligne("I_z", "", "Σ (I_z,i + A_i·(y_i − y_G)²)", "", v["Iz"], "cm⁴", cle="Iz")]),
        ("Modules", "", [
            A.ligne("W_el,y,haut", "fibre haute", "I_y / v", f"{v['Iy']} / {PH.nombre(haut['v'] / 10.0, 4)}", v["W:haut"], "cm³"),
            A.ligne("W_el,y,bas", "fibre basse", "I_y / v", f"{v['Iy']} / {PH.nombre(bas['v'] / 10.0, 4)}", v["W:bas"], "cm³"),
            A.ligne("W_pl,y", "axe d'égales aires", "∫|z − z_pl| dA", "", v.get("Wpl_y", "—"), "cm³")])]


def fiche() -> Dict:
    prep = BS.preparer(EX.exemple(EXEMPLE), CADRE)
    res, v = prep["resultat"], prep["valeurs"]
    href = FO.lien("sections", fiche="formules")
    corps = FO.entete("Formules de section", "aire, centre de gravité, Huygens-Steiner, axes principaux — la méthode de l'éditeur",
                      sel_exemple(), href, "la section de référence (HEA 200 + plat 220 × 12) ; la section en cours est remplacée",
                      "Ouvrir cet exemple dans l'éditeur")
    reperes = ("y horizontal (vers la droite), z vertical (vers le haut), l'origine où l'on veut : les positions sont relatives.",
               "I_y = ∫(z − z_G)² dA : la flexion autour de l'axe HORIZONTAL (axe fort d'un I debout) ; I_z = ∫(y − y_G)² dA.",
               "Un trou, une entaille ou une coupe n'enlève que la matière réellement présente : une zone commune compte une fois.",
               "α : angle de l'axe principal 1 (inertie maximale) avec y, positif dans le sens trigonométrique.",
               "Unités : cm², cm⁴, cm³ ; les cotes en mm.")
    legende = (("A_i ; y_i ; z_i", "aire et centre de la zone i", "cm² ; mm"), ("I_y,i ; I_z,i", "inerties PROPRES de la zone i", "cm⁴"),
               ("y_G ; z_G", "centre de gravité de la section", "mm"), ("I_1 ; I_2", "inerties principales (maximale, minimale)", "cm⁴"),
               ("v", "distance de G à la fibre extrême", "mm"), ("W_el ; W_pl", "modules élastique et plastique", "cm³"))
    figure = (f'<figure class="rdm-dessin fo-dessin">{DS.figure(prep)}'
              f'<figcaption class="rdm-aide">L\'exemple de référence : HEA 200 et plat 220 × 12 posé dessus (z = 101 mm). G : centre de gravité.</figcaption></figure>')
    formules = FO.section("1 · Une frontière : intégrales de Green",
                          '<p>La matière est bornée par des segments et des ARCS exacts. Sur chaque segment, les sommes ci-dessous '
                          '(c<sub>k</sub> = y<sub>k</sub>·z<sub>k+1</sub> − y<sub>k+1</sub>·z<sub>k</sub>) sont exactes ; un arc ajoute sa '
                          'corde et son segment circulaire en forme fermée.</p>'
                          + FO.formules([FO.formule(s_, f_, "", nom_) for s_, nom_, f_ in FS.GREEN]), "fo-gen")
    formules += FO.section("2 · Aire et centre de gravité", FO.formules([
        FO.formule("A", "Σ A_i", "cm²", "une zone enlevée compte A_i < 0"),
        FO.formule("y_G", "Σ A_i·y_i / Σ A_i", "mm"), FO.formule("z_G", "Σ A_i·z_i / Σ A_i", "mm")]), "fo-gen")
    formules += FO.section("3 · Huygens-Steiner : les inerties par rapport à G", FO.formules([
        FO.formule("I_y", "Σ (I_y,i + A_i·(z_i − z_G)²)", "cm⁴"), FO.formule("I_z", "Σ (I_z,i + A_i·(y_i − y_G)²)", "cm⁴"),
        FO.formule("I_yz", "Σ (I_yz,i + A_i·(y_i − y_G)·(z_i − z_G))", "cm⁴", "nul si la section a un axe de symétrie parallèle à y ou à z")]), "fo-gen")
    formules += FO.section("4 · Axes principaux", FO.formules([
        FO.formule("I_1,2", "(I_y + I_z)/2 ± √(((I_y − I_z)/2)² + I_yz²)", "cm⁴", "inerties maximale et minimale"),
        FO.formule("tan 2α", "−2·I_yz/(I_y − I_z)", "", "α = ½·atan2(−2·I_yz ; I_y − I_z) : l'axe 1 avec y, sens trigonométrique")]), "fo-gen")
    formules += FO.section("5 · Rayons de giration et modules", FO.formules([
        FO.formule("i_y", "√(I_y/A)", "mm"), FO.formule("W_el,y", "I_y/v", "cm³", "à chaque fibre extrême, cherchée sur la frontière exacte"),
        FO.formule("W_pl,y", "∫|z − z_pl| dA", "cm³", "z_pl : l'axe d'égales aires — section d'un seul matériau")]), "fo-gen")
    formules += FO.section("6 · Formes simples : le moteur contre la formule", _formes(), "fo-coef")
    t = res.get("torsion") or {}
    it = (t.get("It") or {})
    formules += FO.section("7 · Torsion, gauchissement, centre de cisaillement", f'<p>I<sub>t</sub> de l\'exemple : {PH.inertie(it["valeur"]) + " cm⁴ — " + C.esc(it.get("methode") or "") if it.get("valeur") is not None else "non calculé — " + C.esc(it.get("raison") or "")}. '
                           'Torsion de Saint-Venant, gauchissement, centre de cisaillement, aires de cisaillement : chaque valeur vient avec sa '
                           'méthode et son domaine, ou « non calculé » et sa raison (volet Détails de l\'éditeur).</p>', "fo-gen")
    corps += FO.flux(figure, formules)
    corps += FO.repli("Repère, conventions, légende", f'<div class="fo-cols">{FO.puces("Repère et conventions", reperes)}{FO.legende(legende)}</div>')
    corps += FO.section("Exemple numérique · HEA 200 + plat", f'<p class="fo-exd">HEA 200 (catalogue de la Bibliothèque Acier, congés en arcs exacts) et '
                        f'plat 220 × 12 posé dessus, son centre à z = 101 mm.</p>{_tableau(prep)}{A.feuille(_feuille(prep))}', "fo-ex")
    ex = [(sel_exemple(k), "", nom, "ouvrir dans l'éditeur", False) for k, nom in BS.EXEMPLES]
    choix = FO.choix([FO.etape(1, "Fiche", [({"fiche": "formules"}, "", "Formules de section", "aire, G, Steiner, axes principaux", True)]),
                      FO.etape(2, "Exemples de l'éditeur", ex)],
                     "Un exemple s'ouvre dans l'éditeur d'un toucher ; la section en cours est remplacée.")
    entete = A.entete_impression("Formules de section", "caractéristiques géométriques", ["Méthode de l'éditeur de section ; exemple HEA 200 + plat 220 × 12."])
    tableau = f'<div class="rdm rdm-fo rdm-fo-s">{entete}{choix}<article class="fo-fiche" data-fiche="formules">{corps}</article></div>'
    autres = f'<button type="button" class="btn"{A.sel(sel_exemple())}>{C.icon("calculator")}<span>Ouvrir dans l\'éditeur</span></button>'
    bande = A.bande(v["Iy"], "cm⁴", "I_y", "inertie de l'exemple de référence — " + m("Σ (I_y,i + A_i·(z_i − z_G)²)"),
                    f"HEA 200 + plat 220 × 12 · A = {v['A']} cm², {m('z_G')} = {PH.nombre(res['zG'], 1)} mm", (), autres, "Imprimer la fiche")
    return {"tableau": tableau, "bande": bande}


def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    brut = params if isinstance(params, dict) else {}
    msg = None
    if brut.get("fiche") not in (None, "", "formules"):
        msg = f"« fiche » ignorée : « {str(brut.get('fiche'))[:40]} » n'est pas une fiche des sections"
    f = fiche()
    return {"titre": "Formules de section", "barre": "", "tableau": f["tableau"], "bande": f["bande"],
            "pourquoi": A.volet(BS.TITRE, "caractéristiques géométriques", VOLET, SOURCES), "sources": A.sources(*SOURCES),
            "params": {"fiche": "formules"}, "message": msg}
