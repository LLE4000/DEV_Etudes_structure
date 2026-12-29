# -*- coding: utf-8 -*-
"""La TRACE DES REPLIS (lot DH, G1) : les COUPURES VUES d'un document — la ligne ``i`` d'un repli posée, puis la ligne
``i + 1`` du MÊME repli posée juste dessous, sur la même page, alignée sur elle (à gauche, à droite ou au centre :
une case de tableau calée à droite en est une). C'est entre ces deux lignes-là que l'œil lit une coupure.

- ``Doc.wrap`` (notes A3, notes du kit) et les replis écrits à part qui posent chaque ligne d'un coup (``POSES_EN_TEXTE`` :
  la formule repliée d'un en-tête de tableau A3, ``acier/note_a3/tableau_calcul.py`` ; la légende des diagrammes des
  fondations de grue, ``beton/fondation_grue/schemas.py`` ; le bandeau de la note A4 des assemblages,
  ``acier/assemblages/poutre_poutre/plat_ame/note.py`` — constat de relecture du 16/12/2026) : par les textes posés du
  relevé ;
- ``riche.envelopper`` et les substitutions repliées de ``riche.formule_calee`` : par les lignes posées du relevé
  (``releve_textes.ligne`` : leur repli, leur rang) — une ligne de substitution qui suit se pose en retrait ;
- un ``Paragraph`` de reportlab : par les lignes du PDF lues comme l'œil (``lecture_pdf.lignes``), ses lignes étant celles
  que son repli a calculées. Un filet seulement : aucune note du site n'en pose (vérification du plan, 17/12/2026 : les
  notes poutre et dalle passent par le kit, ``api_web/note_poutre.py`` et ``note_dalle.py`` — ``Doc.wrap``,
  ``riche`` — ; les ``Paragraph`` de l'ancienne mise en page sont retirés depuis le 29/12/2026, le corpus n'en relève aucun).

Rend [(sorte, page, x, y, taille, ligne, suite, zone, repli)] — (x, y) : la ligne ``i`` (y vers le haut, celui du
relevé ; pour un ``Paragraph``, celui du PDF lu, ramené vers le haut)."""


# les replis dont chaque ligne est posée d'un coup (un texte posé du relevé) ; leur CONVENTION pour × + − (décision Q1)
# est dans ``juge_coupures.CONVENTION``
POSES_EN_TEXTE = ("wrap", "tableau", "legende", "bandeau")


def _alignees(x, w, x2, w2, tol=0.6):
    return abs(x2 - x) < tol or abs((x2 + w2) - (x + w)) < tol or abs((x2 + w2 / 2) - (x + w / 2)) < tol


def coupures_vues(rel, lecture=None):
    out, vues = [], set()
    replis = rel["replis"]
    par_texte = {}
    for t in rel["textes"]:
        p, x, y, tl, w, s, f, z = t[:8]
        par_texte.setdefault(s, []).append((p, x, y, tl, w, z))
    for k, rp in enumerate(replis):
        if rp["sorte"] not in POSES_EN_TEXTE or len(rp["lignes"]) < 2:
            continue
        for a, b in zip(rp["lignes"], rp["lignes"][1:]):
            for (p, x, y, tl, w, z) in par_texte.get(a, ()):
                if rp["taille"] is not None and abs(tl - rp["taille"]) > 0.6 * rp["taille"]:
                    continue        # (une taille inconnue — la légende d'un dessin mis à l'échelle — n'est pas comparée)
                if any(p2 == p and 0.5 * tl <= y - y2 <= 2.6 * tl and _alignees(x, w, x2, w2)
                       for (p2, x2, y2, tl2, w2, z2) in par_texte.get(b, ())):
                    cle = (p, round(x, 1), round(y, 1), a, b)
                    if cle not in vues:
                        vues.add(cle)
                        out.append((rp["sorte"], p, x, y, tl, a, b, z, k))
    poses = {}
    for li in rel["lignes"]:
        if li["repli"] is not None and li["sorte"] in ("riche", "formule"):
            poses.setdefault((li["repli"], li["rang"]), []).append(li)
    for (k, i), ls in sorted(poses.items()):
        for a in ls:
            b = next((b for b in poses.get((k, i + 1), ()) if b["page"] == a["page"]
                      and 0 < a["y"] - b["y"] <= 3.2 * max(a["taille"], 1)), None)
            if b is not None:
                cle = (a["page"], round(a["x"], 1), round(a["y"], 1), replis[k]["lignes"][i], replis[k]["lignes"][i + 1])
                if cle not in vues:
                    vues.add(cle)
                    out.append((replis[k]["sorte"], a["page"], a["x"], a["y"], a["taille"], replis[k]["lignes"][i],
                                replis[k]["lignes"][i + 1], a["zone"], k))
    paras = [k for k, rp in enumerate(replis) if rp["sorte"] == "paragraphe"]
    if paras and lecture:
        par_t = {}
        for pg in lecture:
            for ln in pg["lignes"]:
                if len(ln) > 6 and tuple(ln[6]) != (1.0, 0.0):
                    continue                        # (un paragraphe est horizontal)
                par_t.setdefault(" ".join(ln[4].split()), []).append((pg["n"], ln[0], ln[1], ln[2] - ln[0], ln[3], pg["h"]))
        for k in paras:
            ls = [" ".join(x.split()) for x in replis[k]["lignes"]]
            for i, (a, b) in enumerate(zip(ls, ls[1:])):
                for (p, x, yb, w, tl, H) in par_t.get(a, ()):
                    if any(p2 == p and 0.5 * tl <= yb2 - yb <= 2.6 * tl and _alignees(x, w, x2, w2, 1.0)
                           for (p2, x2, yb2, w2, tl2, H2) in par_t.get(b, ())):
                        cle = (p, round(x, 1), round(yb, 1), a, b)
                        if cle not in vues:
                            vues.add(cle)
                            out.append(("paragraphe", p, x, H - yb, tl, replis[k]["lignes"][i],
                                        replis[k]["lignes"][i + 1], -1, k))
                        break
    return out
