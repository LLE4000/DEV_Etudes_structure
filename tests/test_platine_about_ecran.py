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
  6. NOTE : 2 pages A4 paysage sans débordement (défaut + cas figés),
     échelle normalisée, cartouche PLATINE + visserie + rédacteur, γM0 ANB ;
     HYPOTHÈSES ≤ 3 lignes ≤ 110 (textes exacts de la charte) ; sur les
     cas figés : aucun segment perdu, un § du guide toujours précédé de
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

import pymupdf  # noqa: E402

from acier.assemblages.poutre_poutre.platine_about import (entrees, moteur, schemas, note)  # noqa: E402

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
print("\n=== 6. Note (2 pages) ===")
R = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S9", id_red="J. Dupont"))
pdf = note.generer_note(R, {"nom_projet": "Halle A", "partie": "P3/S9", "date": "30/10/2026",
                            "indice": "0", "visserie": "1 rondelle + 1 écrou"})
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("deux pages A4 paysage, sans débordement, échelle et disposition exposées",
    doc.page_count == 2 and not note.derniers_avertissements
    and note.derniere_echelle is not None and note.derniere_disposition is not None,
    str(note.derniers_avertissements))
t1 = doc[0].get_text(); s1 = t1.replace(" ", "").replace("\n", "")
chk("page 1 : bandeau, en-tête compact, hypothèses, tableaux, conclusion",
    "VÉRIFIÉ" in s1 and "Platine 190×150×10 S355" in t1 and "Groupe 3 × 2 (p3 90, 1 plan)" in t1
    and "VEd 125,0 kN" in t1 and "rotule à la face de l'âme porteuse" in t1
    and "PLATINE D'ABOUT" in t1.upper() and "ASSEMBLAGE VÉRIFIÉ à l'ELU" in t1)
chk("page 1 : conclusion avec γM0 ANB (pas de γM1 : aucune instabilité ici)",
    "(γM0 : ANB belge)" in t1 and "γM1" not in t1)
lignes = note.lignes_hypotheses(R)
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères (note_kit.empaqueter)",
    1 <= len(lignes) <= 3 and all(len(l) <= 110 for l in lignes), str([len(l) for l in lignes]))
# lot A (16/11/2026) : le harnais suit — βw·γM2·fy/(√2·fu) avec fu = 470 (tableau 3.3 ANB) : 0,55 → 0,60·tw
chk("HYPOTHÈSES : textes exacts de la charte (défaut : NEd = 0, grugeage, cat A)",
    lignes == ["Articulé : rotule à la face de l'âme porteuse (MSB P5 §2.2) ; groupe centré, VEd/n par boulon.",
               "Platine : hp ≥ 1,36·p3 → rupture de bloc, k = 1,0 ; grugeage : section réduite, bras tp + c "
               "(MSB P5 §4.2.4).",
               # (lot de clôture du 27/11/2026, L19 : le harnais suit — cordons hp − 2a, poutre grugée maintenue au déversement)
               "Cordons hp − 2a, pleine résistance 0,60·tw = 5,1 mm ; γM0 1,00 (ANB) · γM2 1,25 ; maintenue au déversement."],
    str(lignes))
l_elu = note.lignes_hypotheses(moteur.compute(dict(N_Ed=60, cat="B")))
l_ty = note.lignes_hypotheses(moteur.compute(dict(N_Ed=60, nat_N=entrees.NAT_TYING, p3_u=140, bp_u=200, hp_u=180,
                                                   n1_u=2, p1_u=80, e1_u=50)))
l_ty2 = note.lignes_hypotheses(moteur.compute(dict(N_Ed=60, nat_N=entrees.NAT_TYING, d_nt=0, l_n=0, cat="B", gamma_M2n=1.2)))
# Point 10 de la consolidation (01/11/2026) : un § du guide porte TOUJOURS « MSB P5 » (un § nu est de l'EN 1993-1-8) ;
# le paquetage (lexicographique, « MSB P5 » une fois par ligne si possible) garde les formes longues des cordons.
chk("HYPOTHÈSES : variantes (NEd ELU cat B ; tying k = 0,5 ; tying sans grugeage, γM2 ≠ γM2,net)",
    # (lot de clôture du 27/11/2026, L19 : le harnais suit — cordons hp − 2a, poutre grugée maintenue au déversement ; la forme la plus courte des cordons garde la gorge, sans le facteur 0,60·tw)
    l_elu[1:] == ["Platine hp ≥ 1,36·p3 → k = 1,0 ; grugeage : bras tp + c (MSB P5 §4.2.4) ; NEd ELU avec VEd (§6.2.4).",
                  "Cordons hp − 2a, pleine résistance 5,1 mm ; γM0 1,00 (ANB) · γM2 1,25 · γM3 1,25 ; maintenue au déversement."]
    and l_ty[1:] == ["Platine hp < 1,36·p3 → k = 0,5 ; grugeage : bras tp + c (MSB P5 §4.2.4) ; tying : fu/γMu "
                     "(MSB P5 §2.3).",
                     "Cordons hp − 2a, pleine résistance 5,1 mm ; γM0 1,00 (ANB) · γM2 1,25 · γMu 1,10 ; maintenue au déversement."]
    and l_ty2[1:] == ["Platine : hp ≥ 1,36·p3 → rupture de bloc, k = 1,0 ; tying : force de chaînage seule, "
                      "fu/γMu (MSB P5 §2.3).",
                      "Cordons hp − 2a, pleine résistance 5,1 mm ; γM0 1,00 · γM2 1,25 · γM2,net 1,20 · "
                      "γM3 1,25 · γMu 1,10."],
    str(l_elu + l_ty + l_ty2))
t2 = doc[1].get_text(); s2 = t2.replace(" ", "").replace("\n", "")
chk("page 2 : PLAN DE PRINCIPE, trois vues titrées, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("ÉLÉVATION", "VUEENPLAN", "VUEDEDROITE"))
    and "Échelle1:" in s2)
chk("page 2 : cartouche PLATINE + visserie + Ø des trous + p3",
    "190×150×10 S355" in t2 and "par boulon : 1 rondelle + 1 écrou" in t2 and "trous Ø22" in t2
    and "3 × 2 (p3 90)" in t2)
chk("le rédacteur saisi figure au cartouche de la note (p. 1 et p. 2) — amendement 3, un champ saisi et jamais lu",
    "J. Dupont" in t1 and "J. Dupont" in t2)
with open("tests/ref_platine_about.json", encoding="utf-8") as fh:
    REF = json.load(fh)
nb = 0
for nom, cas in REF.items():
    p = note.generer_note(moteur.compute(cas["inp"]), {})
    dc = pymupdf.open(stream=p, filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements or note.derniere_echelle is None:
        nb += 1
        print("      ", nom, dc.page_count, note.derniere_echelle, note.derniers_avertissements)
chk(f"les {len(REF)} cas figés : 2 pages, échelle trouvée, sans débordement", nb == 0, str(nb))
# (28/12/2026, étape 3 de la migration — la comptabilité des contrôles a TROUVÉ) Quatre contrôles de la partie « Charte »
# ne tenaient pas à l'écran Streamlit : ils lisent les entrées du module et les hypothèses de sa note, que le site garde.
# Ils sont rétablis tels quels.
chk("GROUPES sans note morte", not any(g_.get("note") for g_ in entrees.GROUPES))
pertes, trop = [], []
for nom, cas in REF.items():
    Rc = moteur.compute(cas["inp"])
    segs = note.segments_hypotheses(Rc)
    ls = note.lignes_hypotheses(Rc)
    txt = " ".join(ls)
    if len(ls) > 3 or any(len(l) > 110 for l in ls):
        trop.append((nom, [len(l) for l in ls]))
    for s in segs:
        formes = [s] if isinstance(s, str) else list(s)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
chk(f"HYPOTHÈSES des {len(REF)} cas figés : ≤ 3 lignes ≤ 110, aucun segment perdu", not trop and not pertes,
    str(trop + pertes))
import re  # noqa: E402
_msb_nu = re.compile(r"(?<!MSB P5 )§(4\.2|3\.2|2\.)")
nus = [(nom, l) for nom, cas in REF.items() for l in note.lignes_hypotheses(moteur.compute(cas["inp"])) if _msb_nu.search(l)]
nus += [("variante", l) for l in l_elu + l_ty + l_ty2 if _msb_nu.search(l)]
chk(f"HYPOTHÈSES : aucun renvoi au guide sans « MSB P5 » ({len(REF)} cas figés + variantes)", not nus, str(nus[:3]))
doubles = [(nom, l) for nom, cas in REF.items() for l in note.lignes_hypotheses(moteur.compute(cas["inp"]))
           if l.count("MSB P5") > 1]
chk(f"HYPOTHÈSES : « MSB P5 » au plus une fois par ligne ({len(REF)} cas figés ; la variante tying k = 0,5 en "
    "garde deux, faute de place, écart écrit)", not doubles and l_ty[1].count("MSB P5") == 2, str(doubles[:3]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
