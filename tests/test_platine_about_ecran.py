# -*- coding: utf-8 -*-
"""Dessins et note du module platine d'about.

(27/12/2026, migration vers le seul site, étape 3) L'écran Streamlit de ce module est retiré avec
l'application. Les parties de cette suite qui le pilotaient (AppTest : navigation, écran, source unique,
prédimensionnement, benchmark et exports, étanchéité, Tableau 3.3 non conforme, charte) sont parties avec lui ;
restent les contrôles du code que le site garde.

Chaque garantie rougit si on la retire :
  5. DESSINS : SVG valides (3 vues × écran/fabrication) ; la portée ne
     glisse QUE verticalement (pas de jeu gh) ; renvois de perçage, zt ;
     répartition des cotes SANS doublon sur le plan de principe ; les
     semelles de la vue en plan.
  6. NOTE A3 (celle que le site imprime ; 29/12/2026, étape 5 — la suite SUIT : la mise en page A4 est retirée) :
     des pages de calcul puis le plan de principe, sans débordement (défaut + cas figés),
     échelle normalisée, cartouche PLATINE + visserie + rédacteur, γM0 au tableau des limites ;
     HYPOTHÈSES ≤ 3 lignes ≤ 110 (textes exacts, sobres) ; sur les
     cas figés : aucun segment sobre perdu, un § du guide toujours précédé de
     « MSB P5 », une fois par ligne ; les GROUPES des entrées sans note morte.

Lancement : python3 tests/test_platine_about_ecran.py
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages import note_a3_mots as MOTS  # noqa: E402
from acier.assemblages.poutre_poutre.platine_about import (entrees, moteur, schemas, note,  # noqa: E402
                                                           note_a3 as N3)
from note_a3_lue import lire  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("\n=== 5. Dessins ===")
R0 = moteur.compute(dict())
for nom, fab in (("écran", False), ("fabrication", True)):
    for f, excl in (("elevation", schemas.EXCLURE_ELEVATION), ("plan", schemas.EXCLURE_PLAN),
                    ("vue_droite", schemas.EXCLURE_DROITE)):
        o = schemas.options_fabrication(excl, 12) if fab else schemas.options_ecran(R0)
        svg = getattr(schemas, f)(R0, o).svg(identifiant="t")
        ET.fromstring(svg)
poutre = next(p for p in schemas.elevation(R0, schemas.options_ecran(R0)).corps
              if p.get("t") == "g" and p.get("grp") == "beamS")
chk("SVG valides (3 vues × écran/fabrication) ; la portée glisse VERTICALEMENT seulement (pas de jeu gh)",
    poutre.get("drag2") == "d_top" and not poutre.get("drag"))
svg_ec = schemas.elevation(R0, schemas.options_ecran(R0)).svg()
chk("élévation écran : glissement vertical seul exposé (data-drag2 sans data-drag), poignées n1",
    'data-drag2="d_top"' in svg_ec and "data-drag=" not in svg_ec
    and 'data-action="n1_u:+1"' in svg_ec and 'data-action="n1_u:-1"' in svg_ec)
sd = schemas.vue_droite(R0, schemas.options_fabrication(schemas.EXCLURE_DROITE, 12))
face = next(p for p in sd.corps if p["t"] == "poly" and "pp" in p["cls"])
xs = sorted(pt[0] for pt in face["pts"])
chk("vue de droite : âme porteuse rompue des deux côtés, platine et coupe de la portée",
    xs[0] < xs[1] - 1.5 and xs[-1] > xs[-2] + 1.5
    and sum(1 for p in sd.corps if p["t"] == "rect" and "co" in p["cls"]) == 1
    and sum(1 for p in sd.corps if p["t"] == "circle" and "bo" in p["cls"]) == 6)
se = schemas.elevation(R0, schemas.options_fabrication(schemas.EXCLURE_ELEVATION, 12)).svg()
sp = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, 12)).svg()
sdv = sd.svg()
chk("fabrication : renvois 6×Ø22 (élévation, vue de droite) et r 10 ; zt sur la vue de droite",
    ">6×Ø22<" in se and ">6×Ø22<" in sdv and ">r 10<" in se and ">zt 50<" in sdv)
chk("fabrication : pas d'étiquette de cote nulle (dc,inf 0, Δz 0)", ">dc,inf 0<" not in se and ">Δz 0<" not in se)
cotes = ("hp = 190", "zp 50", "p3 = 90", "bp = 150", "c = 150", "tp 10", "e1 35")
doubles = [c for c in cotes if (se + sp + sdv).count(">" + c + "<") > 1]
absentes = [c for c in cotes if (se + sp + sdv).count(">" + c + "<") == 0]
chk("chaque cote de fabrication posée UNE fois sur la planche (hp, zp, p3, bp, c, tp, e1)",
    not doubles and not absentes, f"doubles {doubles} absentes {absentes}")


def semelles_dessus_ok(R):
    """Les SEMELLES de la vue en plan, vues de dessus (25/11/2026 : « on voit la semelle, on voit l'âme » — le
    harnais SUIT : il contrôlait deux arêtes cachées, que la vue ne porte plus) : celle de la porteuse ENTIÈRE, de
    −bP/2 à +bP/2 — jamais rabattue dans le champ —, celle de la portée large de bS, de la fin du grugeage SUPÉRIEUR
    (l'about sans grugeage) jusqu'au bord droit de la vue ; plus aucune arête cachée."""
    d = schemas.plan(R, schemas.options_ecran(R))

    def polys(classe):
        out = []

        def rec(prims):
            for q in prims:
                if q.get("t") == "poly" and classe in q.get("cls", []):
                    out.append(q)
                rec(q.get("enfants") or [])
        rec(d.corps)
        return out

    def cachees(prims):
        return any((q.get("t") == "path" and "hd" in q.get("cls", [])) or cachees(q.get("enfants") or []) for q in prims)

    sp_, ss_ = polys("sfp"), polys("sfs")
    if len(sp_) != 1 or len(ss_) != 1 or cachees(d.corps):
        return False
    xp = [q[0] for q in sp_[0]["pts"]]; xs = [q[0] for q in ss_[0]["pts"]]; ys = [q[1] for q in ss_[0]["pts"]]
    debut = R.tw_P / 2 + R.t_p + (float(R.u.l_n) if float(R.u.d_nt) > 0 else 0.0)
    return (abs(min(xp) + R.b_P / 2) < 1e-6 and abs(max(xp) - R.b_P / 2) < 1e-6
            and abs(min(xs) - debut) < 1e-6 and abs(min(ys) + R.b_S / 2) < 1e-6 and abs(max(ys) - R.b_S / 2) < 1e-6
            and max(xs) >= debut + 40 and d.viewbox[0] <= -R.b_P / 2 and d.viewbox[0] + d.viewbox[2] >= max(xs) - 1e-6)


chk("vue en plan : semelle de la porteuse entière (± bP/2), semelle de la portée depuis la fin du grugeage supérieur, "
    "dans le champ — défaut, grugé en bas, porteuse étroite sans grugeage, grugeage long",
    semelles_dessus_ok(R0) and semelles_dessus_ok(moteur.compute(dict(d_nb=40, l_n=60)))
    and semelles_dessus_ok(moteur.compute(dict(profil_P="IPE 300", d_top=50, d_nt=0, l_n=0, z_C=55)))
    and semelles_dessus_ok(moteur.compute(dict(l_n=300))))
# ================================================================
print("\n=== 6. Note A3 ===")
R = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S9", id_red="J. Dupont"))
L = lire(N3, R, {"nom_projet": "Halle A", "partie": "P3/S9", "date": "30/10/2026",
                 "indice": "0", "visserie": "1 rondelle + 1 écrou"})
chk("A3 paysage : deux pages de calcul puis le plan de principe, sans débordement, échelle et disposition exposées",
    not L.defauts() and L.rendu.note.pages == 2, str(L.defauts()))
t1 = L.pages[0]; s1 = t1.replace(" ", "").replace("\n", "")
n1 = " ".join(t1.split())          # le PDF coupe les lignes : on cherche dans le texte normalisé
chk("page 1 : bandeau, en-tête compact, hypothèses ; la conclusion au pied du calcul",
    "VÉRIFIÉ" in s1 and "Platine 190×150×10 S355" in t1 and "Groupe 3 × 2 (p3 90, 1 plan)" in t1
    and "VEd 125,0 kN" in t1 and "rotule à la face de l'âme porteuse" in t1
    and "PLATINE D'ABOUT" in t1.upper() and "ASSEMBLAGE VÉRIFIÉ à l'ELU" in L.calc)
# (29/12/2026 — la suite SUIT : la note A4 écrivait « (γM0 : ANB belge) » à sa conclusion ; la note A3 écrit γM0 avec sa
#  valeur au tableau des limites de calcul, et n'en répète pas l'origine — constat porté à la relecture de l'étape 7)
chk("les limites de calcul écrivent γM0 avec sa valeur (pas de γM1 : aucune instabilité ici)",
    "fy/γM0 = 355/1,00" in L.calc and "γM1" not in " ".join(L.pages))
lignes = N3.TYPE.hypotheses(R)
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères, imprimées sur la page 1 (note_a3_mots.hypotheses)",
    1 <= len(lignes) <= 3 and all(len(l) <= 110 for l in lignes) and all(l in n1 for l in lignes),
    str([len(l) for l in lignes]))
# lot A (16/11/2026) : le harnais suit — βw·γM2·fy/(√2·fu) avec fu = 470 (tableau 3.3 ANB) : 0,55 → 0,60·tw
# (29/12/2026 — la suite SUIT : les lignes de la note A3 sont SOBRES ; γM0 et γM2 se lisent au tableau des limites)
chk("HYPOTHÈSES : textes exacts (défaut : NEd = 0, grugeage, cat A)",
    lignes == ["Articulé : rotule à la face de l'âme porteuse (MSB P5 §2.2) ; groupe centré, VEd/n par boulon.",
               "Platine : hp ≥ 1,36·p3 → rupture de bloc, k = 1,0 ; grugeage : section réduite, bras tp + c "
               "(MSB P5 §4.2.4).",
               # (lot de clôture du 27/11/2026, L19 : le harnais suit — cordons hp − 2a, poutre grugée maintenue au déversement)
               "Cordons sur hp − 2a (§4.5.1, §4.5.3.3), pleine résistance 0,60·tw = 5,1 mm ; maintenue au déversement."],
    str(lignes))
R_ty2 = moteur.compute(dict(N_Ed=60, nat_N=entrees.NAT_TYING, d_nt=0, l_n=0, cat="B", gamma_M2n=1.2))
l_elu = N3.TYPE.hypotheses(moteur.compute(dict(N_Ed=60, cat="B")))
l_ty = N3.TYPE.hypotheses(moteur.compute(dict(N_Ed=60, nat_N=entrees.NAT_TYING, p3_u=140, bp_u=200, hp_u=180,
                                               n1_u=2, p1_u=80, e1_u=50)))
l_ty2 = N3.TYPE.hypotheses(R_ty2)
# Point 10 de la consolidation (01/11/2026) : un § du guide porte TOUJOURS « MSB P5 » (un § nu est de l'EN 1993-1-8) ;
# le paquetage (lexicographique, « MSB P5 » une fois par ligne si possible) garde les formes longues des cordons.
chk("HYPOTHÈSES : variantes (NEd ELU cat B ; tying k = 0,5 ; tying sans grugeage, γM2 ≠ γM2,net)",
    # (lot de clôture du 27/11/2026, L19 : le harnais suit — cordons hp − 2a, poutre grugée maintenue au déversement ; la forme la plus courte des cordons garde la gorge, sans le facteur 0,60·tw)
    l_elu[1:] == ["Platine : hp ≥ 1,36·p3 → rupture de bloc, k = 1,0 ; grugeage : section réduite, bras tp + c "
                  "(MSB P5 §4.2.4).",
                  "NEd ELU avec VEd (§6.2.4) ; cordons hp − 2a, pleine résistance 5,1 mm ; γM3 1,25 ; maintenue au déversement."]
    and l_ty[1:] == ["Platine hp < 1,36·p3 → k = 0,5 ; grugeage : bras tp + c (MSB P5 §4.2.4) ; tying : fu/γMu "
                     "(MSB P5 §2.3).",
                     "Cordons hp − 2a, pleine résistance 0,60·tw = 5,1 mm ; γMu 1,10 ; maintenue au déversement (saisie)."]
    and l_ty2[1:] == ["Platine : hp ≥ 1,36·p3 → rupture de bloc, k = 1,0 ; tying : force de chaînage seule, "
                      "fu/γMu (MSB P5 §2.3).",
                      "Cordons sur hp − 2a (§4.5.1, §4.5.3.3), pleine résistance 0,60·tw = 5,1 mm ; γM3 1,25 · γMu 1,10."],
    str(l_elu + l_ty + l_ty2))
# (29/12/2026) γM2,net ≠ γM2 n'est plus dit aux hypothèses de la note A3 : il se lit, avec sa valeur, aux limites de calcul
chk("γM2,net ≠ γM2 : la limite de la section nette l'écrit avec sa valeur (fu/γM2,net = 470/1,20)",
    "fu/γM2,net = 470/1,20" in lire(N3, R_ty2).calc)
t2 = L.plan; s2 = t2.replace(" ", "").replace("\n", "")
n2 = " ".join(t2.split())
chk("plan de principe : trois vues titrées, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("ÉLÉVATION", "VUEENPLAN", "VUEDEDROITE"))
    and "Échelle1:" in s2)
chk("plan de principe : cartouche PLATINE + visserie + Ø des trous + p3",
    "190×150×10 S355" in n2 and "par boulon : 1 rondelle + 1 écrou" in n2 and "trous Ø22" in n2
    and "3 × 2 (p3 90)" in n2)
chk("le rédacteur saisi figure à la page 1 et au cartouche du plan — amendement 3, un champ saisi et jamais lu",
    "J. Dupont" in t1 and "J. Dupont" in t2)
with open("tests/ref_platine_about.json", encoding="utf-8") as fh:
    REF = json.load(fh)
nb = 0
for nom, cas in REF.items():
    Lc = lire(N3, moteur.compute(cas["inp"]))
    if Lc.defauts():
        nb += 1
        print("      ", nom, Lc.defauts())
chk(f"les {len(REF)} cas figés : des pages de calcul puis le plan de principe, échelle trouvée, sans débordement",
    nb == 0 and len(REF) == 13, f"{nb} {len(REF)}")
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) Quatre contrôles de la partie « Charte »
# ne tenaient pas à l'écran Streamlit : ils lisent les entrées du module et les hypothèses de sa note, que le site garde.
# Ils sont rétablis tels quels. (29/12/2026 : ils lisent désormais les hypothèses de la note A3, et ses segments SOBRES.)
chk("GROUPES sans note morte", not any(g_.get("note") for g_ in entrees.GROUPES))
pertes, trop = [], []
HYP = {nom: N3.TYPE.hypotheses(moteur.compute(cas["inp"])) for nom, cas in REF.items()}
for nom, cas in REF.items():
    segs = MOTS.segments_sobres(note.segments_hypotheses(moteur.compute(cas["inp"])))
    ls = HYP[nom]
    txt = " ".join(ls)
    if len(ls) > 3 or any(len(l) > 110 for l in ls):
        trop.append((nom, [len(l) for l in ls]))
    for s in segs:
        formes = [s] if isinstance(s, str) else list(s)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
chk(f"HYPOTHÈSES des {len(REF)} cas figés : ≤ 3 lignes ≤ 110, aucun segment sobre perdu", not trop and not pertes,
    str(trop + pertes))
import re  # noqa: E402
_msb_nu = re.compile(r"(?<!MSB P5 )§(4\.2|3\.2|2\.)")
nus = [(nom, l) for nom in REF for l in HYP[nom] if _msb_nu.search(l)]
nus += [("variante", l) for l in l_elu + l_ty + l_ty2 if _msb_nu.search(l)]
chk(f"HYPOTHÈSES : aucun renvoi au guide sans « MSB P5 » ({len(REF)} cas figés + variantes)", not nus, str(nus[:3]))
doubles = [(nom, l) for nom in REF for l in HYP[nom] if l.count("MSB P5") > 1]
chk(f"HYPOTHÈSES : « MSB P5 » au plus une fois par ligne ({len(REF)} cas figés ; la variante tying k = 0,5 en "
    "garde deux, faute de place, écart écrit)", not doubles and l_ty[1].count("MSB P5") == 2, str(doubles[:3]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
