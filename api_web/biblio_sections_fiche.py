# -*- coding: utf-8 -*-
"""La vue « FORMULAIRE » de la rubrique Sections (docs/site/BIBLIOTHEQUE_AUTRES.md § 9.4) : la fiche « FORMULES DE
SECTION » — ce que le constructeur calcule, écrit avant tout chiffre : les intégrales de Green d'un contour, l'aire et
le centre de gravité, Huygens-Steiner, les axes principaux, les modules et les rayons de giration ; les formes simples
qui contrôlent le moteur ; les propriétés NON calculées et pourquoi ; puis l'exemple de référence (HEA 200 + plat 220 × 12
posé dessus) calculé par le moteur, avec son tableau de Huygens-Steiner et sa feuille.

Le constructeur (vue « Calculer ») reste l'entrée de la rubrique ; cette fiche se lit et s'imprime sans rien saisir, et
« Ouvrir cet exemple dans le calculateur » charge la section de référence (ou l'un des six exemples). Ce fichier choisit,
compose et formate : les nombres viennent de rdm/sections.py et rdm/formulaire_sections.py.
"""
from typing import Dict, Optional

from api_web import biblio_autres as A
from api_web import biblio_formulaire as FO
from api_web import biblio_sections as BS
from api_web import commun as C
from rdm import formulaire_sections as FS
from rdm import sections as S

n, r, m = A.n, A.r, A.m
EXEMPLE = BS.EXEMPLES[0]                     # « HEA + plat » : HEA 200 et plat 220 × 12 posé dessus (z = 101 mm)


def sel_exemple(els) -> Dict:
    return dict(BS._jeu(els), vue="calculer", g="Iy")


def _formes() -> str:
    """Les formes simples : la formule écrite, évaluée, face au moteur (intégrales de Green sur le contour)."""
    corps, forme = "", None
    for li in FS.formes_simples():
        if li["forme"] != forme:
            forme = li["forme"]
            d = " ; ".join(f"{k} = {C.fr(v, 0)}" for k, v in li["donnees"].items())
            corps += f'<tr class="fo-g"><th colspan="5">{C.esc(forme)} <span>{d} mm</span></th></tr>'
        corps += (f'<tr><th>{m(li["sym"])}</th><td class="fo-e">{m(li["formule"])}</td>'
                  f'<td>{r(li["valeur"], 1)}</td><td>{r(li["moteur"], 1)}</td><td>{r(li["ecart"] * 100, 4)} %</td></tr>')
    ec = FS.ecart_polygone_inscrit()
    return (f'<div class="fo-tab-c"><table class="fo-tab fo-tab-g fo-formes"><thead><tr><th>Grandeur</th><th>Formule</th>'
            f'<th>Formule<span>mm², mm⁴</span></th><th>Moteur (Green)<span>mm², mm⁴</span></th><th>Écart</th></tr></thead><tbody>{corps}</tbody></table></div>'
            f'<p class="rdm-aide">Un rond est un polygone INSCRIT de {FS.N_CERCLE} côtés : son aire est plus petite de {r(abs(ec["A"]) * 100, 4)} % et son '
            f'inertie de {r(abs(ec["I"]) * 100, 4)} % (écarts exacts du polygone inscrit) — rectangles et triangles, des polygones, sont exacts.</p>')


def fiche() -> Dict:
    nom_ex, els = EXEMPLE
    _L, o = BS.lire(BS._jeu(els))
    bons = [e["el"] for e in o["els"] if e.get("el")]
    car = S.caracteristiques(bons)
    href = FO.lien("sections", fiche="formules")
    corps = FO.entete("Formules de section", "aire, centre de gravité, Huygens-Steiner, axes principaux — la méthode du constructeur",
                      sel_exemple(els), href, "la section de référence (HEA 200 + plat 220 × 12) ; la section en cours est remplacée",
                      "Ouvrir cet exemple dans le calculateur")
    reperes = ("y horizontal (vers la droite), z vertical (vers le haut), l'origine où l'on veut : les positions sont relatives.",
               "I_y = ∫z² dA : la flexion autour de l'axe HORIZONTAL (axe fort d'un I debout) ; I_z = ∫y² dA.",
               "Un ÉVIDEMENT compte son aire et ses moments avec le signe moins.",
               "α : angle de l'axe principal 1 (inertie maximale) avec y, positif dans le sens trigonométrique.",
               "Unités de la feuille : cm, cm², cm⁴, cm³ ; les contours en mm.")
    legende = (("A_i ; y_i ; z_i", "aire et centre de gravité de l'élément i", "cm² ; cm"), ("I_y,i ; I_z,i ; I_yz,i", "inerties PROPRES de l'élément i (par son G)", "cm⁴"),
               ("y_G ; z_G", "centre de gravité de la section", "cm"), ("I_1 ; I_2", "inerties principales (maximale, minimale)", "cm⁴"),
               ("v", "distance de G à la fibre extrême", "cm"), ("i", "rayon de giration", "cm"), ("W_el ; W_pl", "modules élastique et plastique", "cm³"))
    figure = (f'<figure class="rdm-dessin fo-dessin">{BS.dessin(o, car, [], interactif=False)}'
              f'<figcaption class="rdm-aide">L\'exemple de référence : {C.esc(nom_ex)} — HEA 200 et plat 220 × 12 posé dessus (z = 101 mm). '
              f'G : centre de gravité · 1, 2 : axes principaux.</figcaption></figure>')
    # les FORMULES d'abord, à côté du dessin au PC ; le repère, les conventions et la légende repliés dessous
    formules = FO.section("1 · Un contour : intégrales de Green",
                          '<p>Chaque élément est un contour polygonal fermé (sommets y<sub>k</sub>, z<sub>k</sub>, sens trigonométrique ; '
                          'c<sub>k</sub> = y<sub>k</sub>·z<sub>k+1</sub> − y<sub>k+1</sub>·z<sub>k</sub>). Pour un polygone ces sommes sont EXACTES ; '
                          'les congés et les cercles sont discrétisés (36 segments par congé, 180 par cercle, comme le catalogue).</p>'
                          + FO.formules([FO.formule(s_, f_, "", nom_) for s_, nom_, f_ in FS.GREEN]), "fo-gen")
    formules += FO.section("2 · Aire et centre de gravité", FO.formules([
        FO.formule("A", "Σ A_i", "cm²", "un évidement compte A_i < 0"),
        FO.formule("y_G", "Σ A_i·y_i / Σ A_i", "cm"), FO.formule("z_G", "Σ A_i·z_i / Σ A_i", "cm")]), "fo-gen")
    formules += FO.section("3 · Huygens-Steiner : les inerties par rapport à G", FO.formules([
        FO.formule("I_y", "Σ (I_y,i + A_i·(z_i − z_G)²)", "cm⁴"), FO.formule("I_z", "Σ (I_z,i + A_i·(y_i − y_G)²)", "cm⁴"),
        FO.formule("I_yz", "Σ (I_yz,i + A_i·(y_i − y_G)·(z_i − z_G))", "cm⁴", "nul si la section a un axe de symétrie parallèle à y ou à z")]), "fo-gen")
    formules += FO.section("4 · Axes principaux", FO.formules([
        FO.formule("I_1,2", "(I_y + I_z)/2 ± √(((I_y − I_z)/2)² + I_yz²)", "cm⁴", "inerties maximale et minimale"),
        FO.formule("tan 2α", "−2·I_yz/(I_y − I_z)", "", "α = ½·atan2(−2·I_yz ; I_y − I_z) : l'axe 1 avec y, sens trigonométrique"),
        FO.formule("I_1 = I_2", "(I_y + I_z)/2", "cm⁴", "si I_y = I_z et I_yz = 0 : toute direction est principale")]), "fo-gen")
    formules += FO.section("5 · Rayons de giration et modules", FO.formules([
        FO.formule("i_y", "√(I_y/A)", "cm"), FO.formule("W_el,y", "I_y/v", "cm³", "à chaque fibre extrême (sup., inf.) ; le plus petit gouverne"),
        FO.formule("W_pl,y", "∫|z − z_pl| dA", "cm³", "z_pl : l'axe d'égales aires (dichotomie) — section d'un seul matériau")]), "fo-gen")
    formules += FO.section("6 · Formes simples : le moteur contre la formule", _formes(), "fo-coef")
    nc = "".join(f'<li><b>{m(t)}</b> : non calculé — {m(S.NON_CALCULES[k])}</li>' for k, t in
                 (("centre_cisaillement", "Centre de cisaillement"), ("torsion", "Inertie de torsion I_t"), ("gauchissement", "Inertie de gauchissement I_w")))
    formules += FO.section("7 · Propriétés non calculées", f'<ul class="fo-m fo-nc">{nc}</ul><p class="rdm-aide">Pour un profilé du catalogue seul, ces '
                           'valeurs sont celles du catalogue (Bibliothèque Acier › Profilés) ; une section composée demande un calcul de Saint-Venant '
                           '(éléments finis) que cet outil ne fait pas.</p>', "fo-gen")
    corps += FO.flux(figure, formules)
    corps += FO.repli("Repère, conventions, légende", f'<div class="fo-cols">{FO.puces("Repère et conventions", reperes)}{FO.legende(legende)}</div>')
    av = [x for x in BS._controles_catalogue(o)]
    corps += FO.section(f"Exemple numérique · {nom_ex}", f'<p class="fo-exd">HEA 200 (catalogue de la Bibliothèque Acier) et plat 220 × 12 posé dessus, son '
                        f'centre à z = 101 mm. {" ".join(av)}</p>{BS._tableau_steiner(car)}{A.feuille(BS._feuille(car, o))}', "fo-ex")
    # le choix : la fiche, et les six exemples du constructeur (ils s'ouvrent dans « Calculer »)
    ex = [({**sel_exemple(e)}, "", nom, "ouvrir dans le calculateur", False) for nom, e in BS.EXEMPLES]
    choix = FO.choix([FO.etape(1, "Fiche", [({"fiche": "formules"}, "", "Formules de section", "aire, G, Steiner, axes principaux", True)]),
                      FO.etape(2, "Exemples du constructeur", ex)],
                     "Le constructeur (« Calculer ») compose la section ; un exemple s'y ouvre d'un clic, la section en cours est remplacée.")
    entete = A.entete_impression("Formules de section", "caractéristiques géométriques", ["Méthode du constructeur de section ; exemple HEA 200 + plat 220 × 12."])
    tableau = f'<div class="rdm rdm-fo rdm-fo-s">{entete}{choix}<article class="fo-fiche" data-fiche="formules">{corps}</article></div>'
    autres = f'<button type="button" class="btn"{A.sel(sel_exemple(els))}>{C.icon("calculator")}<span>Ouvrir dans le calculateur</span></button>'
    bande = A.bande(r(car["Iy"] / 1e4), "cm⁴", "I_y", "inertie de l'exemple de référence — " + m("Σ (I_y,i + A_i·(z_i − z_G)²)"),
                    f"HEA 200 + plat 220 × 12 · A = {r(car['A'] / 100)} cm², {m('z_G')} = {r(car['zG'], 1)} mm", (), autres, "Imprimer la fiche")
    return {"tableau": tableau, "bande": bande}


def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    brut = params if isinstance(params, dict) else {}
    msg = None
    if brut.get("fiche") not in (None, "", "formules"):
        msg = f"« fiche » ignorée : « {str(brut.get('fiche'))[:40]} » n'est pas une fiche des sections"
    f = fiche()
    titre = "Section quelconque"
    return {"titre": "Formules de section", "barre": "", "tableau": f["tableau"], "bande": f["bande"],
            "pourquoi": A.volet(titre, "caractéristiques géométriques", BS.VOLET, BS.SOURCES), "sources": A.sources(*BS.SOURCES),
            "params": {"fiche": "formules"}, "message": msg}
