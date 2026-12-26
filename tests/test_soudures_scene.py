# -*- coding: utf-8 -*-
"""La SCÈNE des soudures (acier/soudures/scene.py) et le dessin de l'écran « phrase » (api_web/soudures_dessin.py) sur les
cas de la RECETTE du cahier (§ 6, § 16) : ce que l'œil lit.

  1. AUCUNE ÉTIQUETTE N'EN COUVRE UNE AUTRE : le SVG rendu (les deux vues, Assemblage et Efforts), aux tailles de toile
     du téléphone, de la tablette et du PC — chaque étiquette est un <g> fait d'un <rect> et d'un <text> ; deux boîtes ne
     se recouvrent pas de plus de 1,5 px (la mesure du harnais du navigateur). Et la scène elle-même : les étiquettes que
     ``scene.etiquettes`` place ne se recouvrent pas (``scene.chevauchements``) ni ne couvrent un cordon.
  2. LES MÊMES NOMBRES PARTOUT : le taux de la carte, celui du point critique dessiné et celui du résumé de la note sont le
     même texte (``affichage.taux_texte`` du moteur) ; G, le moment en G et le bras de la carte se lisent, écrits pareil,
     dans la vue Efforts ; la phrase de l'écran est celle du résumé (le .stab) — une source (R2).
  3. LA SCÈNE EST COMMUNE : le dessin de l'écran place ses étiquettes par ``scene.etiquettes`` (la note PDF de la partie
     suivante la lira de même) — les textes dessinés sont ceux que la scène a placés.
  4. UNE CHARGE PAS ENCORE POSÉE (« charge ? ») ne dessine ni point critique ni flèche de flux (tous les points seraient
     ex æquo à 0 %).
  5. L'ENCART DE LA COUPE (deux plats) : aucun texte sur le point de charge, aucun hors de l'encart.
  6. CE QUE LE DESSIN MONTRE D'UN CAS (07/12/2026) : deux plats « par plat », la charge du plat qui gouverne (pas le
     total) ; le montant, le texte de sa charge placé par la scène (au téléphone, il ne couvre plus l'étiquette d'un arc ;
     contre paroi, la force le long de l'axe en ⊙/⊗) ; deux copies d'un cordon ne font pas un angle.
  7. UNE SCÈNE, DEUX DESSINS (07/12/2026, RS5 partie 2) : le croquis de la note PDF (``croquis.py``) et le dessin de l'écran
     (``soudures_dessin.py``) placent leurs étiquettes par la même ``scene.etiquettes`` ; G, le bras, Mz,G et les taux
     critiques du croquis sont, mot pour mot, ceux de l'écran, et le PDF les écrit (R2).

Chaque garantie rougit si on la retire (mutations à la fin).

Lancement : python3 tests/test_soudures_scene.py (depuis la racine du dépôt).
"""
import copy
import html
import math
import os
import re
import sys
from html.parser import HTMLParser

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.soudures import affichage as AFF  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import scene as SCN  # noqa: E402
from acier.soudures import topologie as TP  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_dessin as SD  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  ✓ " if cond else "  ✗ ") + nom + ("" if cond else f"  [{info}]"))


def mod(e, chemin, valeur):
    m = S.modifier(e, chemin.split("/"), valeur)
    if m and not isinstance(m, C.Info):
        raise AssertionError(f"{chemin} = {valeur!r} refusé : {m}")
    return e


def texte(h: str) -> str:
    h = re.sub(r"<(template)[^>]*>.*?</\1>", " ", h, flags=re.S)
    h = re.sub(r"</?su[bp]>", "", h)                                        # (« M<sub>z,G</sub> » se lit « Mz,G » : lot DH, étape 5)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : le dessin écrit l'indice d'un effort, « V<tspan>y</tspan> −32,5 kN », comme la phrase ;
    #  un <tspan> n'y porte qu'un indice ou ce qui le suit, il se lit collé)
    h = re.sub(r"</?tspan[^>]*>", "", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


# ------------------------------------------------------------------ les cas de la recette (les chemins de l'écran)
def cas_recette():
    out = {}
    out["C du bureau"] = S.etat_bureau()
    out["dessus et dessous"] = mod(S.etat_bureau(), "bords/droite/actif", "0")
    e = S.etat_bureau()
    for b in ("haut", "bas"):
        mod(e, f"bords/{b}/actif", "0")
    out["verticale seule"] = e
    out["tout autour"] = mod(S.etat_bureau(), "bords/gauche/actif", "1")
    out["1 passe"] = mod(S.etat_bureau(), "passes", "continue")
    e = mod(S.etat_bureau(), "deux_plats/mode", "symetrie")
    out["2 plats symétriques"] = mod(e, "efforts/Vy", "-65")
    out["2 plats, N refusé"] = mod(copy.deepcopy(e), "efforts/N", "5")
    e = mod(mod(copy.deepcopy(out["2 plats, N refusé"]), "deux_plats/mode", "par_plat"), "plats/0/N", "5")
    out["2 plats par plat"] = e
    out["montant CHS"] = S.etat_montant()
    out["montant, torseur en G"] = mod(mod(S.etat_montant(), "charge/enG", "1"), "efforts/MY", "1")
    out["montant incliné 30°"] = mod(mod(S.etat_montant(), "pose", "incline"), "pose/angle", "30")
    out["montant contre paroi"] = mod(S.etat_montant(), "pose", "paroi")
    out["un arc"] = mod(S.etat_montant(), "soudure", "arc")
    out["deux arcs opposés"] = mod(mod(mod(S.etat_montant(), "soudure", "arc"), "arcs/0/centre", "180"), "soudure", "deux")
    return out


TOILES = {"téléphone": (390, 430), "tablette": (820, 560), "PC": (900, 640)}
ATTENDUS = {          # (taux de la carte, G, moment en G, bras) — la recette du cahier (§ 16)
    "C du bureau": ("19,8 %", "G (365,68 ; 0,00)", "Mz,G +11,885 kN·m", "bras 365,68"),
    "dessus et dessous": ("22,7 %", "G (335,00 ; 0,00)", None, None),
    "verticale seule": ("97,3 %", "G (410,00 ; 0,00)", "Mz,G +13,325 kN·m", None),
    "tout autour": ("11,2 %", None, None, None),
    "1 passe": ("18,3 %", None, None, None),
    "2 plats symétriques": ("19,8 %", "G (365,68 ; 0,00)", None, None),
    "2 plats par plat": ("23,6 %", None, None, None),
    "montant CHS": ("15,6 %", None, "My,G +1,000 kN·m", None),
    "montant, torseur en G": ("15,6 %", None, None, None),
    "montant incliné 30°": ("13,7 %", None, None, None),
    "montant contre paroi": ("0,4 %", None, None, None),
    "deux arcs opposés": ("35,3 %", None, None, None),
}


class _Lecteur(HTMLParser):
    """Les étiquettes d'un SVG écrit pour le HTML (des attributs sans valeur : ce n'est pas du XML) : chaque <g> dont les
    enfants sont exactement un <rect> puis un <text>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pile = []          # [balise, enfants directs, texte en cours (le <text>)]
        self.boites = []
        self.vb = None
        self.dans_texte = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "svg" and self.vb is None:
            self.vb = [float(x) for x in a["viewbox"].split()]
        if self.pile:
            self.pile[-1][1].append((tag, a))
        if tag == "text" or self.dans_texte:
            self.dans_texte += 1
        self.pile.append([tag, [], ""])

    def handle_startendtag(self, tag, attrs):
        if self.pile:
            self.pile[-1][1].append((tag, dict(attrs)))

    def handle_data(self, data):
        if self.dans_texte:
            for x in reversed(self.pile):
                if x[0] == "text":
                    x[2] += data
                    break

    def handle_endtag(self, tag):
        if not self.pile:
            return
        x = self.pile.pop()
        if self.dans_texte:
            self.dans_texte -= 1
        if x[0] == "text" and self.pile:
            self.pile[-1].append(x[2])
        if x[0] == "g" and [t for t, _ in x[1]] == ["rect", "text"]:
            r = x[1][0][1]
            xx, yy, w, h = (float(r.get(k)) for k in ("x", "y", "width", "height"))
            texte_ = x[3] if len(x) > 3 else ""
            self.boites.append((re.sub(r"\s+", " ", texte_).strip(), xx, yy, xx + w, yy + h))


def boites(svg: str):
    """Les étiquettes du SVG : (texte, x1, y1, x2, y2) en unités du dessin, et la boîte de vue (viewBox)."""
    lec = _Lecteur()
    lec.feed(svg)
    return lec.boites, lec.vb


def chevauchements_svg(svg: str, largeur: float, tol_px: float = 1.5):
    bs, vb = boites(svg)
    s = largeur / vb[2]
    out = []
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            a, b = bs[i], bs[j]
            ix = min(a[3], b[3]) - max(a[1], b[1])
            iy = min(a[4], b[4]) - max(a[2], b[2])
            if ix * s > tol_px and iy * s > tol_px:
                out.append(f"{a[0]} × {b[0]}")
    return out


def phrase_ecran(donnees: str) -> str:
    """La phrase telle que l'écran la montre au PC : #sdr-phrase sans le mot du cas (« S1 ▾ »), sans les formes courtes du
    téléphone ni les signes de bascule."""
    h = donnees[donnees.index('id="sdr-phrase"'):donnees.index('id="sdr-editeur"')]
    h = re.sub(r'<button[^>]*data-sd-mot="cas"[^>]*>.*?</button>', "", h, flags=re.S)
    h = h[h.index(">") + 1:h.rindex("</div>")]
    h = re.sub(r'<span class="sdr-court"[^>]*>.*?</span>', "", h, flags=re.S)
    h = re.sub(r'<span class="sdr-sous"[^>]*>⇄</span>', "", h)
    h = re.sub(r'<span class="sdr-sous"[^>]*>', " ", h)                     # (une précision du mot : « (−32,5 par plat) »)
    h = re.sub(r'<span class="sdr-sep"[^>]*>·</span>', " · ", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h))).strip()


def rendre(e, toile):
    e = copy.deepcopy(e)
    e["toile"] = {"largeur": toile[0], "hauteur": toile[1]}
    return S.resultat(e)


CAS = cas_recette()

# ====================================================================== 1 · aucune étiquette n'en couvre une autre
print("\n1 · aucune étiquette n'en couvre une autre (SVG rendu, deux vues, trois toiles)")
for nom, e in CAS.items():
    for fmt, toile in TOILES.items():
        r = rendre(e, toile)
        for v in r["vues"]:
            ch = chevauchements_svg(v["svg"], toile[0])
            n = len(boites(v["svg"])[0])
            chk(f"{nom} · {fmt} · {v['cle']} : {n} étiquette(s), aucune chevauchée", n > 0 and not ch, "; ".join(ch[:4]) or "aucune étiquette")
print("\n1 bis · la scène : les étiquettes placées ne se recouvrent pas et ne couvrent aucun cordon")
for nom, e in CAS.items():
    cas = e["cas"][e["actif"]]
    res = ET.verifier(cas)
    sc = SCN.scene(cas, res, SD.options_vue(cas))
    for vue in ("assemblage", "efforts"):
        for k in (0.4, 1.0):
            labs = SCN.etiquettes(sc, vue, k)
            ch = SCN.chevauchements(labs)
            sur = SCN.sur_cordon(sc, labs, k)
            chk(f"{nom} · {vue} · k {k} : {len(labs)} étiquette(s) placées, ni chevauchement ni cordon couvert", labs and not ch and not sur,
                f"{ch[:3]} {sur[:3]}")

# ====================================================================== 2 · les mêmes nombres partout
print("\n2 · les mêmes nombres partout : carte, dessin, résumé, phrase")
for nom, e in CAS.items():
    att = ATTENDUS.get(nom)
    r = rendre(e, TOILES["PC"])
    cas = e["cas"][e["actif"]]
    res = ET.verifier(cas)
    carte = texte(r["resultat"])
    taux_carte = re.search(r'<span class="sdr-taux"[^>]*>([^<]*)</span>', r["resultat"]).group(1)
    attendu = AFF.taux_texte(res["taux_max"]) if res.get("taux_max") is not None else None
    if att:
        chk(f"{nom} : la carte dit {att[0]} (recette)", html.unescape(taux_carte) == att[0], taux_carte)
    if attendu and res["statut"] not in ("impossible",) and res.get("taux_max") is not None and not (res.get("deux_plats") or {}).get("refus"):
        chk(f"{nom} : taux de la carte = texte du moteur ({attendu})", html.unescape(taux_carte) == attendu, taux_carte)
        assemblage = texte(r["vues"][0]["svg"])
        crit = [c for c in (res.get("critiques") or [])]
        if crit:
            chk(f"{nom} : le point critique dessiné porte le même taux", attendu in assemblage or attendu in texte(r["vues"][1]["svg"]), assemblage[:160])
        chk(f"{nom} : le résumé de la note porte le même taux (affichage.taux_nombre)", r["resume"]["taux"] == AFF.taux_nombre(res["taux_max"]),
            r["resume"])
    efforts = texte(r["vues"][1]["svg"]) if len(r["vues"]) > 1 else ""
    if att:
        plat = cas["config"] == "C8" and (cas["params"].get("prereglage") or {}).get("nom") in SCN.PLATS
        for x in att[1:]:
            if x and plat:       # (un plat : G, Mz,G et le bras se lisent aussi dans la vue Efforts, écrits pareil)
                chk(f"{nom} : « {x} » dans la carte ET dans la vue Efforts", x in carte and x in efforts, f"carte : {x in carte} · efforts : {x in efforts}")
            elif x:              # (un montant : le moment en G se lit dans la carte ; la vue Efforts dit l'axe neutre et les faces)
                chk(f"{nom} : « {x} » dans la carte", x in carte, carte[:200])
    phrase = re.sub(r"\s+", " ", r["resume"]["phrase"])                     # (les insécables d'un nombre et de son unité y restent)
    chk(f"{nom} : la phrase du résumé (.stab) est celle de l'écran, mot pour mot", phrase == phrase_ecran(r["donnees"]), f"{phrase} ≠ {phrase_ecran(r['donnees'])}")

# ====================================================================== 3 · la scène est commune : les textes dessinés sont ceux qu'elle place
print("\n3 · la scène est commune : chaque étiquette dessinée est une étiquette que scene.etiquettes a placée")
_vraie = SCN.etiquettes
_placees = []


def _espion(*a, **k):
    labs = _vraie(*a, **k)
    _placees.extend(labs)
    return labs


SD.SC.etiquettes = _espion
try:
    for nom in ("C du bureau", "montant CHS", "2 plats symétriques", "deux arcs opposés"):
        for i, vue in enumerate(("assemblage", "efforts")):
            _placees.clear()
            r = rendre(CAS[nom], TOILES["PC"])
            svg = r["vues"][i]["svg"]
            dessines = [t for t, *_ in boites(svg)[0]]
            places = {re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", lab["texte"]))).strip() for lab in _placees}
            orphelins = [t for t in dessines if re.sub(r"\s+", " ", t).strip() not in places]
            chk(f"{nom} · {vue} : {len(dessines)} étiquette(s) dessinée(s), toutes placées par la scène", dessines and not orphelins, orphelins[:5])
finally:
    SD.SC.etiquettes = _vraie

# ====================================================================== 4 · une charge pas encore posée
print("\n4 · « charge ? » : ni point critique, ni flux")
e = S.nouvel_etat()
mod(e, "prereglage", "c_gauche")
r = rendre(e, TOILES["PC"])
cas = e["cas"][0]
sc = SCN.scene(cas, ET.verifier(cas), SD.options_vue(cas))
chk("charge absente : la scène n'a ni critique ni station", not sc["critiques"] and not sc["stations"], (len(sc["critiques"]), len(sc["stations"])))
chk("charge absente : le dessin n'écrit aucun « 0,0 % »", "%" not in texte(r["vues"][0]["svg"]), texte(r["vues"][0]["svg"])[:200])
chk("charge absente : « charge ? » est dessinée", "charge ?" in texte(r["vues"][0]["svg"]))
chk("charge absente : la carte dit « Charge à poser »", "Charge à poser" in texte(r["resultat"]), texte(r["resultat"])[:120])

# ====================================================================== 5 · l'encart de la coupe des deux plats
# (04/12/2026, vu sur les captures de P5 : sur une ligne, « efforts de chaque plat » et « N = +5 kN : partage ✕ » passaient
#  sous le point de charge, le cercle rouge du bas de la coupe) — chaque texte de l'encart, sa boîte estimée comme la
#  scène estime une étiquette (SC.largeur_texte, sans le fond), reste DANS l'encart et hors du cercle.
print("\n5 · l'encart de la coupe : aucun texte sur le point de charge, aucun hors de l'encart")


def defauts_coupe(svg: str):
    m = re.search(r'<svg[^>]*data-sd-encart="coupe"[^>]*viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>(.*?)</svg>', svg, re.S)
    if not m:
        return ["pas d'encart de coupe"]
    lv, hv, corps_svg = float(m.group(1)), float(m.group(2)), m.group(3)
    c = re.search(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)"', corps_svg)
    cx, cy, rc = (float(v) for v in c.groups())
    out = []
    for x, y, fs, s in re.findall(r'<text x="([\d.]+)" y="([\d.]+)" font-size="([\d.]+)"[^>]*>([^<]*)</text>', corps_svg):
        x, y, fs, s = float(x), float(y), float(fs), html.unescape(s)
        x2 = x + SCN.largeur_texte(s, fs) - 12.0
        y1, y2 = y - fs, y + 0.25 * fs
        if x2 > lv or y2 > hv:
            out.append(f"« {s} » hors de l'encart")
        if x < cx + rc + 1 and x2 > cx - rc - 1 and y1 < cy + rc + 1 and y2 > cy - rc - 1:
            out.append(f"« {s} » sur le point de charge")
    return out


for nom in ("2 plats symétriques", "2 plats, N refusé", "2 plats par plat"):
    svg = rendre(CAS[nom], TOILES["PC"])["vues"][0]["svg"]
    d = defauts_coupe(svg)
    chk(f"{nom} : l'encart de la coupe est lisible ({len(re.findall('<text', svg.split('data-sd-encart')[-1]))} textes)", not d, d)

# ====================================================================== 6 · ce que le dessin montre d'un cas (07/12/2026)
print("\n6 · deux plats par plat : la charge du plat qui gouverne ; le montant : sa charge placée ; un doublon n'est pas un angle")
TEL = (390, 560)               # la toile du téléphone au repos (390 × 844 : la phrase, la barre, la carte repliée)


def labels_tel(e, vue="assemblage"):
    cas = e["cas"][e["actif"]]
    res = ET.verifier(cas)
    sc = SCN.scene(cas, res, SD.options_vue(cas))
    cad = SCN.cadre(sc, TEL[0], TEL[1] - 50, SD._marges(sc, True, vue == "efforts"))
    return sc, SCN.etiquettes(sc, vue, 1.0 / cad["s"], [cad["x1"], cad["y1"], cad["x2"], cad["y2"]])


sc_pp, _ = labels_tel(CAS["2 plats par plat"])
svg_pp = texte(rendre(CAS["2 plats par plat"], TOILES["PC"])["vues"][0]["svg"])
chk("2 plats par plat : la charge dessinée est celle du plat qui gouverne (Vy −32,5 · N +5, « plat avant »), pas le total −65",
    sc_pp["charge"].get("plat") == "plat avant" and {c["cle"]: c["valeur"] for c in sc_pp["charge"]["composantes"]} == {"Vy": -32.5, "N": 5.0}
    and "Vy −32,5 kN (plat avant)" in svg_pp and "−65" not in svg_pp, (sc_pp["charge"], svg_pp[:200]))
for nom in ("C du bureau", "2 plats symétriques", "2 plats par plat"):
    _, labs = labels_tel(CAS[nom])
    ch_ = [lab["texte"] for lab in labs if lab["cle"].startswith("charge:")]
    chk(f"{nom} : au téléphone, les textes de la charge ({' · '.join(ch_)}) sont placés par la scène, aucun ne couvre une étiquette",
        any(t.startswith("Vy") for t in ch_) and not [x for x in SCN.chevauchements(labs) if "charge:" in x[0] or "charge:" in x[1]], SCN.chevauchements(labs))
for nom in ("montant CHS", "un arc", "deux arcs opposés", "montant contre paroi"):
    sc_m, labs = labels_tel(CAS[nom])
    ch_ = [lab for lab in labs if lab["cle"] == "charge"]
    chk(f"{nom} : au téléphone, le texte de la charge est une étiquette de la scène, posée sans couvrir un point critique",
        len(ch_) == 1 and ch_[0]["texte"] == "Fx +1 kN" and not [x for x in SCN.chevauchements(labs) if "charge" in x], (ch_, SCN.chevauchements(labs)))
svg_m = rendre(CAS["deux arcs opposés"], TOILES["PC"])["vues"][0]["svg"]
chk("deux arcs opposés : le texte de la charge est dessiné à la place que la scène lui a donnée", "Fx +1 kN" in texte(svg_m), texte(svg_m)[:160])
E_DBL = S._etat_doublon()
d_dbl = TP.angles(E_DBL["cas"][0]["params"])
chk("deux copies d'un même cordon : aucune marque d'angle entre elles (elles se recouvrent : un doublon)", not d_dbl, d_dbl)
e_cop = copy.deepcopy(CAS["C du bureau"])
mod(e_cop, "prereglage", "perso")
els = e_cop["cas"][0]["params"]["elements"]
els.append(copy.deepcopy(els[0]))
ang = TP.angles(e_cop["cas"][0]["params"])
chk("le C personnalisé et son haut dupliqué : les deux angles du C, aucun entre le haut et sa copie",
    not [a for a in ang if sorted(a["elements"]) == [0, len(els) - 1]] and len(ang) >= 2, [a["id"] for a in ang])

# ====================================================================== 7 · une scène, deux dessins : l'écran (SVG) et la note (PDF)
print("\n7 · une scène, deux dessins : le croquis de la note (PDF) écrit les nombres du dessin de l'écran (SVG)")
from acier.soudures import note as NT  # noqa: E402
CLES_EFFORTS = ("g", "bras", "mg")


def _net(t: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", t))).strip()


def deux_dessins(e):
    """Les étiquettes que la scène a placées pour l'écran (vues assemblage et efforts) et pour la note (vue note), et le texte
    de la page 1 du PDF — par un espion sur ``scene.etiquettes``, la seule porte des deux dessins."""
    vues = {}
    vraie = SCN.etiquettes

    def espion(sc, vue, *a, **k):
        labs = vraie(sc, vue, *a, **k)
        vues[vue] = {lab["cle"]: _net(lab["texte"]) for lab in labs if lab.get("texte")}
        return labs

    SCN.etiquettes = espion
    try:
        rendre(e, TOILES["PC"])
        import pymupdf
        # (NA4 4/7, suit la note A3 : la garde, puis la page du cas — le croquis est en page 2 du document ; un indice de la
        #  scène s'y écrit en ligne, « M_z » → « Mz », comme les formules)
        with pymupdf.open(stream=NT.generer_note(e, e["cas"][e["actif"]], {}), filetype="pdf") as doc:
            p1 = " ".join(doc[1].get_text().split())
    finally:
        SCN.etiquettes = vraie
    return vues, p1


from acier.note_a3.developpement import unites as unites_a3  # noqa: E402


def ecarts_dessins(vues, p1):
    out = []
    note, eff, ass = vues.get("note", {}), vues.get("efforts", {}), vues.get("assemblage", {})
    for cle in CLES_EFFORTS:
        if cle in eff and note.get(cle) != eff[cle]:
            out.append(f"{cle} : écran « {eff[cle]} » ≠ note « {note.get(cle)} »")
    for cle, t in ass.items():
        if cle.startswith("critique:") and note.get(cle) != t:
            out.append(f"{cle} : écran « {t} » ≠ note « {note.get(cle)} »")
    for cle, t in note.items():
        # (NA5 4/4, le test SUIT la décision du 13/12/2026 : la note écrit ce que peint le croquis avec les unités de
        #  l'A3, « kNm » — ``developpement.unites``, la règle du kit ; l'écran garde « kN·m »)
        if not cle.startswith(("pastille:", "cote:")) and unites_a3(re.sub(r"(?<=[^\W\d_])_(?=[^\W_])", "", " ".join(t.split()))) not in p1:
            out.append(f"{cle} : « {t} » absent de la page 1 du PDF")
    return out


for nom in ("C du bureau", "2 plats symétriques", "montant CHS"):
    vues, p1 = deux_dessins(CAS[nom])
    lus = [vues.get("note", {}).get(c) for c in CLES_EFFORTS + tuple(k for k in vues.get("note", {}) if k.startswith("critique:"))]
    chk(f"{nom} : G, bras, Mz,G et taux critiques du croquis PDF = ceux du dessin de l'écran, et écrits dans le PDF ({' · '.join(x for x in lus if x)})",
        "note" in vues and "efforts" in vues and any(k.startswith("critique:") for k in vues["note"]) and not ecarts_dessins(vues, p1),
        ecarts_dessins(vues, p1)[:4])
vues_c, _ = deux_dessins(CAS["C du bureau"])
chk("C du bureau : le croquis porte G (365,68 ; 0,00), bras 365,68, Mz,G +11,885 kN·m (32,5 × 0,36568) et 19,8 % — les nombres de l'écran",
    vues_c["note"].get("g") == "G (365,68 ; 0,00)" and vues_c["note"].get("bras") == "bras 365,68"
    and vues_c["note"].get("mg") == "Mz,G +11,885 kN·m" and "19,8 %" in vues_c["note"].values(), vues_c.get("note"))


# ====================================================================== 8 · TOUS les textes du dessin (07/12/2026, relecture)
print("\n8 · tous les <text> du dessin (pas seulement les étiquettes à fond) : aucun n'en couvre un autre")


def textes_svg(svg: str):
    """Chaque <text> du dessin (les encarts à part : ils ont leur propre boîte), sa boîte estimée en unités du dessin."""
    svg = re.sub(r'<svg [^>]*data-sd-encart[^>]*>.*?</svg>', "", svg, flags=re.S)
    vb = [float(x) for x in re.search(r'viewBox="([^"]+)"', svg).group(1).split()]
    out = []
    for m in re.finditer(r"<text ([^>]*)>(.*?)</text>", svg, re.S):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        t = html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        if not t or "x" not in a:
            continue
        x, y, fs = float(a["x"]), float(a["y"]), float(a.get("font-size", 12))
        w = len(t) * fs * 0.55
        anc = a.get("text-anchor", "start")
        x1 = x - w / 2 if anc == "middle" else (x - w if anc == "end" else x)
        out.append((t, x1, y - fs / 2, x1 + w, y + fs / 2))
    return out, vb


def textes_chevauches(svg: str, largeur: float, tol_px: float = 2.0):
    bs, vb = textes_svg(svg)
    s_ = largeur / vb[2]
    return [f"{a[0]} × {b[0]}" for i, a in enumerate(bs) for b in bs[i + 1:]
            if (min(a[3], b[3]) - max(a[1], b[1])) * s_ > tol_px and (min(a[4], b[4]) - max(a[2], b[2])) * s_ > tol_px]


TOILES8 = dict(TOILES, **{"390 × 500 (toile 390 × 330)": (390, 330)})


def tous_textes():
    out = {}
    for nom in ("C du bureau", "dessus et dessous", "verticale seule", "tout autour", "2 plats symétriques", "montant CHS", "un arc",
                "deux arcs opposés"):
        for tn, toile in TOILES8.items():
            for v in rendre(CAS[nom], toile)["vues"]:
                c = textes_chevauches(v["svg"], toile[0])
                if c:
                    out[f"{nom} · {tn} · {v['cle']}"] = c
    return out


TT = tous_textes()
chk("huit cas (le C et ses variantes, deux plats, le montant, un et deux arcs), deux vues, quatre toiles (dont 390 × 330) : aucun "
    "texte n'en couvre un autre — « plat » n'est plus sous « a 10 », « face comprimée ⊗ » sous le taux, « + » sur « x », « a 10 » sur "
    "« G », Mz,G sur le taux (une étiquette secondaire se tait plutôt)", not TT, TT)
# (la scène et la carte écrivent les nombres de la même façon : le demi vers le haut sur l'écriture décimale — deux copies
#  nommées, ``scene._arrondi`` et ``soudures_phrase._arrondi``, liées ici)
from api_web import soudures_phrase as SP8  # noqa: E402
r_dd = rendre(CAS["dessus et dessous"], TOILES["PC"])
chk("« dessus et dessous » : le dessin et la carte écrivent Mz,G +10,888 kN·m (10,8875 ; avant, le dessin +10,887)",
    "Mz,G +10,888 kN·m" in texte(r_dd["vues"][1]["svg"]) and "Mz,G +10,888" in texte(r_dd["resultat"])
    and all(SCN._arrondi(x, n) == SP8._arrondi(x, n) for x in (10.8875, -10.8875, 0.125, 1857.385, 365.68181818, 2.5, 1e16) for n in (0, 2, 3)),
    re.findall(r"Mz,G [^<·]*", texte(r_dd["vues"][1]["svg"]))[:1])
_, labs_m = labels_tel(CAS["montant CHS"], "efforts")
chk("le montant, vue Efforts : les noms des faces sont placés par la scène (« face tendue ⊙ », « face comprimée ⊗ »)",
    {l["cle"] for l in labs_m} >= {"face:tendue", "face:comprimee"} and not SCN.chevauchements(labs_m), [l["cle"] for l in labs_m])

# ====================================================================== 9 · le croquis de la note : les places fixes (lot DH, K1.3)
print("\n9 · le croquis de la note A3 : le repère, les noms des pièces, les ⊙/⊗ et l'axe neutre — chaque texte à une place libre")
# (lot DH, K1.3 ; décision du bureau du 17/12/2026) Le croquis peint à une place FIXE le repère (« x », « y », « z »), les
# noms des pièces (« âme », « platine ») et les ⊙/⊗ du flux ; la scène les reçoit (vue « note ») AVANT les taux et s'en tient
# à l'écart lisible de LA règle de place libre (rdm/placement.py). Le nom de l'axe neutre est une étiquette posée à une place
# libre seulement, sinon nommée par la légende ; un ex æquo sans place se tait. Avant : « axe neutre » coupé ou invisible
# dans 106 notes du corpus, un taux sur « âme », « x » ou « z » (registre textes_dessins, correction K1.3).
from acier.soudures import croquis as CQ  # noqa: E402
from acier.soudures import note_a3_vues as NV9  # noqa: E402
from rdm import placement as PL  # noqa: E402

GENE = PL.gene                       # (la règle telle quelle : une mutation de la scène ne change pas le juge d'ici)


class _Plume:
    """Le dessinateur de la note, espionné : chaque texte qu'il écrit (x, ligne de base, texte, corps) ; le reste passe."""

    def __init__(self, d, traces):
        self._d, self._traces = d, traces

    def __getattr__(self, nom):
        return getattr(self._d, nom)

    def t(self, x, y, s, *a, **k):
        self._traces.append((x, y, s, a[1] if len(a) > 1 else k.get("size")))
        return self._d.t(x, y, s, *a, **k)


def croquis_note(e, cas=None):
    """La note A3 d'un cas (``note.generer_note``) et ce que son croquis a fait : chaque mise en place (étiquettes, places
    fixes, cadre, légende), chaque texte que la toile du croquis a peint (``Toile._texte``, pt de la page), et chaque vue
    peinte (son rectangle, les textes écrits dedans)."""
    places, peints, vues = [], [], []
    vraie_mep, vrai_texte, vraie_vue = CQ.mise_en_place, CQ.Toile._texte, NV9.DessinCroquis.peindre

    def mep(sc_, *a, **k):
        r = vraie_mep(sc_, *a, **k)
        places.append((sc_, r))
        return r

    def texte(self, x, y, txt, taille, col, gras, align):
        peints.append((self, x, y, txt, taille, gras, align))
        return vrai_texte(self, x, y, txt, taille, col, gras, align)

    def vue(self, d, x, y, w, h, ech):
        traces = []
        vues.append(((x, y, w, h), traces))
        return vraie_vue(self, _Plume(d, traces), x, y, w, h, ech)

    CQ.mise_en_place, CQ.Toile._texte, NV9.DessinCroquis.peindre = mep, texte, vue
    try:
        NT.generer_note(e, cas or ET.cas_actif(e), {})
    finally:
        CQ.mise_en_place, CQ.Toile._texte, NV9.DessinCroquis.peindre = vraie_mep, vrai_texte, vraie_vue
    return places, peints, vues


def _boite_pl(x0, y0, x1, y1):
    return PL.Boite(x0, -y1, x1, -y0)          # (mm, y vers le haut → la règle, y vers le bas)


def defauts_note(places, peints, vues):
    """Ce qui manque à la règle dans le croquis de la note : un texte peint à une place fixe que la scène n'a pas reçu, une
    étiquette trop près d'une place fixe ou hors du cadre, l'axe neutre ni posé ni en légende, un ex æquo seul nommé, un texte
    sous le cadre de la vue."""
    out = []
    if not places or not vues:
        return ["aucun croquis peint"]
    sc, pl = places[-1]                         # (la mise en place que le croquis a peinte : la dernière demandée)
    s, (cx_mm, cy_mm, cx, cy, _kt), cadre = pl["s"], pl["toile"], pl["cadre"]
    labs = pl["etiquettes"]
    k = 1.0 / s * CQ.F_ETIQ * _kt                # (mm par unité de corps de la scène : celui que la mise en place a donné)

    def mm(x, y):
        return cx_mm + (x - cx) / s, cy_mm + (y - cy) / s

    # 1 · chaque texte que la toile DU CROQUIS peint hors des étiquettes de la scène est une place FIXE déclarée à la scène
    #     (le même texte, son encre dans la boîte déclarée, à 0,05 mm près) : une place, une source (les encarts ont leur toile)
    a_soi = {(round(cx + (lab["x"] - cx_mm) * s, 2), round(cy + (lab["y"] - cy_mm) * s, 2)) for lab in labs}
    for t_, x, y, txt, taille, gras, align in peints:
        if (t_.s, t_.cx_mm, t_.cy_mm, t_.cx, t_.cy) != (s, cx_mm, cy_mm, cx, cy) or (round(x, 2), round(y, 2)) in a_soi:
            continue
        w = CQ.largeur(txt, taille, gras)
        x0 = x - w / 2 if align == "center" else (x if align == "left" else x - w)
        yb = y - taille * 0.34
        (a0, b0), (a1, b1) = mm(x0, yb - PL.DESCENDANTE * taille), mm(x0 + w, yb + PL.ASCENDANTE * taille)
        if not any(t_ == txt and f[0] <= a0 + 0.05 and f[1] <= b0 + 0.05 and a1 <= f[2] + 0.05 and b1 <= f[3] + 0.05
                   for f, _tf, t_ in pl["fixes"]):
            out.append(f"« {txt} » peint à une place fixe que la scène ne connaît pas")
    # 2 · chaque étiquette dans le cadre, à l'écart lisible (la règle) de chaque place fixe
    for lab in labs:
        b = (lab["x"] - lab["w"] / 2, lab["y"] - lab["h"] / 2, lab["x"] + lab["w"] / 2, lab["y"] + lab["h"] / 2)
        if b[0] < cadre[0] - 1e-6 or b[1] < cadre[1] - 1e-6 or b[2] > cadre[2] + 1e-6 or b[3] > cadre[3] + 1e-6:
            out.append(f"« {lab['texte']} » hors du cadre")
        for f, tf, t_ in pl["fixes"]:
            if GENE(_boite_pl(*b), lab["corps"] * k, _boite_pl(*f), tf, s):
                out.append(f"« {lab['texte']} » trop près de « {t_ or 'un symbole'} »")
    # 3 · l'axe neutre dessiné : son nom posé sur le dessin, ou écrit dans la légende — jamais ni l'un ni l'autre, jamais les deux
    (vx, vy, _vw, _vh), traces = vues[-1]
    legende = " ".join(t for _x, _y, t, _c in traces if t and NV9.MOT_AXE in t)
    if CQ.calcule(sc) and (sc.get("hors_plan") or {}).get("axe_neutre"):
        pose = any(lab["cle"] == "axe:neutre" for lab in labs)
        if pose == bool(legende):
            out.append("axe neutre " + ("posé ET en légende" if pose else "ni posé ni en légende"))
    # 4 · un ex æquo seul se tait : le premier point critique porte toujours son taux
    if CQ.calcule(sc) and sc["critiques"] and not any(lab["cle"] == "critique:0" for lab in labs):
        out.append("le premier point critique sans son taux")
    # 5 · rien n'est écrit sous le cadre de la vue (la légende prend sa ligne au croquis)
    for _x, y, t, c in traces:
        if t and c and y - PL.DESCENDANTE * c < vy - 0.5:
            out.append(f"« {t} » sous le cadre de la vue")
    return out


def _gabarit9(cfg, params=None, efforts=None, methode=None):
    c_ = ET.nouveau_cas(cfg)
    c_["params"].update(params or {})
    c_["efforts"].update(efforts or {})
    c_["methode"].update(methode or {})
    return c_


CAS9 = {nom: (e, None) for nom, e in CAS.items()}
CAS9.update({f"gabarit {g}": (S.nouvel_etat(), _gabarit9(g)) for g in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")})
CAS9["C3 ELS"] = (S.nouvel_etat(), _gabarit9("C3", None, {"V": 40}, {"mode": "els"}))


def croquis_cas9():
    """{cas: (défauts, mise en place)} : la note A3 de chaque cas (la recette de l'écran, les gabarits C1 à C8, C3 ELS)."""
    out = {}
    for nom, (e, cas) in CAS9.items():
        places, peints, vues = croquis_note(e, cas)
        out[nom] = (defauts_note(places, peints, vues), places[-1] if places else (None, None))
    return out


R9 = croquis_cas9()
D9 = {nom: d for nom, (d, _p) in R9.items() if d}
chk(f"{len(R9)} notes A3 (la recette de l'écran, les gabarits C1 à C8, C3 ELS) : chaque texte du croquis peint à une place fixe "
    "(le repère, « âme », « platine ») est déclaré à la scène ; aucune étiquette ne touche une place fixe ni ne sort du cadre ; "
    "l'axe neutre est posé OU en légende ; le premier point critique garde son taux ; rien sous le cadre de la vue", not D9, D9)
_poses = [n for n, (_d, (sc_, p_)) in R9.items() if p_ and any(l["cle"] == "axe:neutre" for l in p_["etiquettes"])]
_legende = [n for n, (_d, (sc_, p_)) in R9.items() if p_ and "axe" in p_["legende"]]
_tus = [n for n, (_d, (sc_, p_)) in R9.items() if p_ and CQ.calcule(sc_)
        and len([l for l in p_["etiquettes"] if l["cle"].startswith("critique:")]) < len(sc_["critiques"])]
_ame = [n for n, (_d, (sc_, p_)) in R9.items() if p_ and any(t_ == "âme" for _f, _tf, t_ in p_["fixes"])]
chk("les deux chemins de l'axe neutre sont joués (posé sur le dessin ; sans place, nommé par la légende — le gabarit C2), un ex æquo "
    "s'y tait (le gabarit C1 : le repère tient le coin de son point) et « âme » est une place fixe (le C du bureau)",
    _poses and "gabarit C2" in _legende and "gabarit C1" in _tus and "C du bureau" in _ame, (_poses, _legende, _tus, _ame))


# ====================================================================== mutations
print("\nMUTATIONS (chaque garantie rougit quand on casse ce qu'elle surveille)")
svg_bon = rendre(CAS["C du bureau"], TOILES["PC"])["vues"][0]["svg"]
bs, vb = boites(svg_bon)
t0, x1, y1, x2, y2 = bs[0]
# une étiquette recopiée par-dessus une autre : le contrôle 1 la voit
doublee = svg_bon.replace("</svg>", f'<g><rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}"/><text>copie</text></g></svg>')
chk("mutation : une étiquette posée sur une autre → chevauchement vu", bool(chevauchements_svg(doublee, TOILES["PC"][0])))
_vraie = SCN.etiquettes


def _empilees(*a, **k):                     # un placeur cassé : toutes les étiquettes à la place de la première
    labs = _vraie(*a, **k)
    for lab in labs[1:]:
        lab["x"], lab["y"] = labs[0]["x"], labs[0]["y"]
    return labs


SD.SC.etiquettes = _empilees
try:
    n = sum(len(chevauchements_svg(v["svg"], 390)) for v in rendre(CAS["C du bureau"], TOILES["téléphone"])["vues"])
    chk("mutation : un placeur qui empile les étiquettes → chevauchements vus", n > 0, n)
finally:
    SD.SC.etiquettes = _vraie
vieux_opt = SD.options_vue
SD.options_vue = lambda cas: dict(vieux_opt(cas), charge_absente=False)   # l'absence de charge oubliée
try:
    e = S.nouvel_etat()
    mod(e, "prereglage", "c_gauche")
    r = rendre(e, TOILES["PC"])
    chk("mutation : « charge ? » oubliée → des « 0,0 % » dessinés (le contrôle 4 rougit)", "%" in texte(r["vues"][0]["svg"]))
finally:
    SD.options_vue = vieux_opt
vieille_largeur = SD.LARGEUR_BAS_COUPE
SD.LARGEUR_BAS_COUPE = 1e9                  # le mot du bas de la coupe sur UNE ligne, comme avant le 04/12/2026
try:
    d = defauts_coupe(rendre(CAS["2 plats par plat"], TOILES["PC"])["vues"][0]["svg"])
    chk("mutation : le bas de la coupe sur une ligne → le texte sur le point de charge (le contrôle 5 rougit)", any("point de charge" in x for x in d), d)
finally:
    SD.LARGEUR_BAS_COUPE = vieille_largeur

vraie_ch = SCN._etiquette_charge_tube


def charge_au_bout(P, sc, k, dans):          # (avant le 07/12/2026) le texte au bout de la flèche, sans regarder la place
    F = sc["charge"]["plan"]
    n = math.hypot(F[0], F[1])
    txt = SCN.texte_charge_tube(sc)
    w, h = SCN.largeur_texte(txt, SCN.CORPS["charge"]), SCN.hauteur_texte(SCN.CORPS["charge"])
    return P.retenir({"cle": "charge", "sorte": "charge", "texte": txt, "x": F[0] / n * (36 + w / 2) * k, "y": F[1] / n * 36 * k + 13 * k,
                      "w": w * k, "h": h * k, "corps": SCN.CORPS["charge"]})


vraie_ec = SCN._etiquettes_charge
SCN._etiquettes_charge = lambda P, sc, k, dans: vraie_ec(SCN.Placeur(k), sc, k, dans)   # (avant) écrits à part : personne ne les évite
try:
    _, labs = labels_tel(CAS["2 plats par plat"])
    chk("mutation : les textes de la charge écrits à part → « Vy −32,5 kN (plat avant) » couvre « 23,6 % » (le contrôle 6 rougit)",
        bool([x for x in SCN.chevauchements(labs) if "charge:" in x[0] or "charge:" in x[1]]), SCN.chevauchements(labs))
finally:
    SCN._etiquettes_charge = vraie_ec
SCN._etiquette_charge_tube = charge_au_bout
try:
    _, labs = labels_tel(CAS["deux arcs opposés"])
    chk("mutation : la charge du montant posée sans le placeur → elle couvre l'étiquette d'un arc (le contrôle 6 rougit)",
        bool([x for x in SCN.chevauchements(labs) if "charge" in x]), SCN.chevauchements(labs))
finally:
    SCN._etiquette_charge_tube = vraie_ch
vraie_charge = SCN._charge
SCN._charge = lambda cas, res, sorte: vraie_charge(cas, dict(res, deux_plats=None), sorte)      # le total, comme avant
try:
    sc_m2, _ = labels_tel(CAS["2 plats par plat"])
    chk("mutation : la charge totale dessinée sur le plat par plat → le contrôle 6 rougit", sc_m2["charge"].get("plat") != "plat avant")
finally:
    SCN._charge = vraie_charge

vrai_calcul = NT.Calcul.__init__


def calcul_a_part(self, *a, **k):            # une note qui recalcule son G à part (arrondi au mm, comme une main pressée)
    vrai_calcul(self, *a, **k)
    if self.sc.get("G") is not None:
        self.sc["G"] = [round(self.sc["G"][0]), round(self.sc["G"][1])]


NT.Calcul.__init__ = calcul_a_part
try:
    v_m, p_m = deux_dessins(CAS["C du bureau"])
    chk("mutation : un G du croquis PDF calculé à part → le contrôle 7 le voit", bool(ecarts_dessins(v_m, p_m)), v_m.get("note", {}).get("g"))
finally:
    NT.Calcul.__init__ = vrai_calcul


vraies_etiq = SCN.etiquettes


def _a_l_ancienne(sc, vue, k, *a, **kw):        # le nom du plat et les faces peints comme avant : à leur place fixe
    labs = vraies_etiq(sc, vue, k, *a, **kw)
    par = {l["cle"]: l for l in labs}
    for l in labs:
        if l["cle"] == "nom:plat" and "pastille:haut" in par:
            l["x"], l["y"] = par["pastille:haut"]["x"], par["pastille:haut"]["y"]
        if l["cle"] == "face:comprimee" and "critique:0" in par:
            l["x"], l["y"] = par["critique:0"]["x"], par["critique:0"]["y"]
    return labs


SCN.etiquettes = _a_l_ancienne
try:
    chk("mutation : « plat » et « face comprimée » à leur place d'avant → le contrôle 8 le voit", bool(tous_textes()))
finally:
    SCN.etiquettes = vraies_etiq
vrai_arrondi_sc = SCN._arrondi
SCN._arrondi = lambda x, nd: f"{x:.{nd}f}"                    # l'arrondi binaire d'avant, sur le dessin seulement
try:
    chk("mutation : le dessin arrondi à l'écriture binaire → le contrôle 8 le voit (+10,887 sur le dessin)",
        "Mz,G +10,888 kN·m" not in texte(rendre(CAS["dessus et dessous"], TOILES["PC"])["vues"][1]["svg"]))
finally:
    SCN._arrondi = vrai_arrondi_sc


# (9 · lot DH, K1.3) les places fixes du croquis de la note
def defauts9(nom):
    e_, cas_ = CAS9[nom]
    return defauts_note(*croquis_note(e_, cas_))


vrai_nom_piece, vraies_pieces = CQ._nom_piece, CQ._pieces


def _pieces_ailleurs(T, sc, cadre):          # « âme » peint 30 pt à droite de la place que la scène a reçue
    def decale(T_, sc_, pc, cadre_):
        n = vrai_nom_piece(T_, sc_, pc, cadre_)
        return n and (n[0], (n[1][0] + 30.0 / T_.s, n[1][1]), n[2])
    CQ._nom_piece = decale
    try:
        vraies_pieces(T, sc, cadre)
    finally:
        CQ._nom_piece = vrai_nom_piece


CQ._pieces = _pieces_ailleurs
try:
    _d = defauts9("C du bureau")
    chk("mutation : « âme » peint hors de la place que la scène a reçue → le contrôle 9 le voit", any("« âme »" in x for x in _d), _d)
finally:
    CQ._pieces = vraies_pieces
vraie_gene = SCN.PL.gene
SCN.PL.gene = lambda *a, **k: False             # la scène qui ne regarde plus les places fixes
try:
    _d = defauts9("gabarit C1")
    chk("mutation : la scène sans la règle de place libre → un taux sur le repère (gabarit C1), le contrôle 9 le voit",
        any("trop près" in x for x in _d), _d)
finally:
    SCN.PL.gene = vraie_gene
vrai_hors_plan = CQ._hors_plan


def _axe_pousse(T, sc, cadre, par):           # le nom de l'axe neutre peint 50 pt plus loin que sa place (hors du cadre)
    lab = par.get("axe:neutre")
    vrai_hors_plan(T, sc, cadre, {k_: v_ for k_, v_ in par.items() if k_ != "axe:neutre"})
    if lab:
        x_, y_ = T.P((lab["x"], lab["y"]))
        T.texte((x_ + 50.0, y_), lab["texte"], CQ.PETIT, CQ.VIOLET, mm=False)


CQ._hors_plan = _axe_pousse
try:
    _d = defauts9("C3 ELS")
    chk("mutation : « axe neutre » poussé de 50 pt hors de sa place → le contrôle 9 le voit", any("axe neutre" in x for x in _d), _d)
finally:
    CQ._hors_plan = vrai_hors_plan
vrais_mots = NV9.mots_legende
NV9.mots_legende = lambda *a, **k: [m_ for m_ in vrais_mots(*a, **k) if m_ != NV9.MOT_AXE]
try:
    _d = defauts9("gabarit C2")
    chk("mutation : la légende qui ne nomme pas l'axe neutre refusé → le contrôle 9 le voit (gabarit C2)",
        "axe neutre ni posé ni en légende" in _d, _d)
finally:
    NV9.mots_legende = vrais_mots
vraie_h = NV9._h_legende
NV9._h_legende = lambda n, taille: 0.0          # la légende sans sa hauteur : ses lignes sous le cadre de la vue
try:
    _d = defauts9("gabarit C2")
    chk("mutation : la légende écrite sans sa place → sous le cadre de la vue, le contrôle 9 le voit", any("sous le cadre" in x for x in _d), _d)
finally:
    NV9._h_legende = vraie_h

# ---------------------------------------------------------------------------------------------------------------------
# (lot DH, étape 4, P8 — reliquat 32) G et le bras ne sont JAMAIS posés de force : à une place libre, sinon la légende du
# croquis de la note les nomme. Les cas fixés sont ceux du corpus figé de l'étape 3 où le placeur les posait sans place
# libre (16 poses de G dans 8 notes, 8 du bras dans 4 — les deux premiers : le gabarit C2 et le joint long) ; on compte
# les poses forcées de TOUT le croquis (``scene.POSES_FORCEES``) en rendant leur note ; la mutation « force=True remis »
# rougit.
from acier.soudures import croquis as CQ32  # noqa: E402
from acier.soudures import note as N32  # noqa: E402
from api_web import soudures as S32  # noqa: E402


def _cas32(cfg, params=None, efforts=None):
    c_ = ET.nouveau_cas(cfg)
    c_["params"].update(params or {})
    c_["efforts"].update(efforts or {})
    return c_


CAS_32 = [("gabarit C2", _cas32("C2")),
          ("joint long (βLw = 0,8)", _cas32("C1", {"L_rec": 1200.0, "a": 4.0, "frontaux": 0}, {"N": 600}))]


def poses_forcees_32():
    """Les étiquettes posées sans place libre en rendant la note des cas fixés, et les légendes de leurs croquis."""
    SCN.POSES_FORCEES.clear()
    legendes = []
    vraie_legende = CQ32.legende

    def espion(sc, calc, labs=None):
        out = vraie_legende(sc, calc, labs)
        if labs is not None:
            legendes.append(set(out))
        return out
    CQ32.legende = espion
    try:
        for _n, c_ in CAS_32:
            N32.generer_note(S32.etat_bureau(), copy.deepcopy(c_), {"nom_projet": "E"})
    finally:
        CQ32.legende = vraie_legende
    return list(SCN.POSES_FORCEES), legendes


_p32, _l32 = poses_forcees_32()
chk(f"reliquat 32 · la note des cas où G n'a pas de place libre (gabarit C2, joint long) : aucune étiquette du croquis posée "
    f"de force ({len(CAS_32)} notes) ; leur légende nomme G (« g »)", not _p32 and any("g" in x for x in _l32), (_p32, _l32))
_vrai_poser32 = SCN.Placeur.poser


def _toujours_force(self, cle, sorte, texte, essais, dans=None, force=True, **extra):
    return _vrai_poser32(self, cle, sorte, texte, essais, dans, True, **extra)


SCN.Placeur.poser = _toujours_force
try:
    _m32, _ = poses_forcees_32()
finally:
    SCN.Placeur.poser = _vrai_poser32
chk(f"mutation « force=True remis » : G est de nouveau posé de force, le contrôle rougit ({len(_m32)} poses)",
    any(cle == "g" for cle, _s in _m32), _m32[:4])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("   -", n, "|", str(i)[:400])
sys.exit(1 if KO else 0)
