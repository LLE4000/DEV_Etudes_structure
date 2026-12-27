# -*- coding: utf-8 -*-
"""Note de calcul « Garde-corps » (acier/garde_corps/note.py, version 3 : symboles composés,
formules par groupe, peu de prose). Chaque garantie rougit si on la retire :

  1. FORME : DEUX pages A4 paysage, aucun débordement de colonne, sur le cas par défaut et
     sept variantes (L avec lisses intermédiaires et main courante continue, U à entraxes
     saisis et fin au mur avec un plat et des boulons, murale, Eurocode soudé sur plat avec
     panneau et catégorie C5, scellé sans remplissage, cumul en mode P, section libre) ; moins
     de 2,5 s par note.
  2. PAGE 1, LES HYPOTHÈSES D'ABORD : bandeau (statut, η max, l'élément gouvernant, son
     critère et son cas de charge, la méthode choisie) ; le bloc HYPOTHÈSES en lignes
     « libellé · valeur » (garde-corps, hauteur, montants, main courante, barreaux, lisse basse,
     acier, méthode, limites, fixation) ; les QUATRE CHARGES — le symbole et la valeur sur la
     première ligne, le nom DESSOUS, l'origine en dessous (Tab. 6.12, NBN B 03-004, usage du
     bureau) — et la règle des cas DISTINCTS.
  3. LES SYMBOLES SONT COMPOSÉS : aucun « q_h », « W_el », « s_trib », « σ_adm » brut en page 1 ;
     le texte extrait les lit « qh », « Wel,y », « strib », « σadm » (indices posés en vrai).
  4. LE CALCUL ÉLÉMENT PAR ÉLÉMENT, dans l'ordre de lecture : 1 · MONTANT (pastille η, cas
     gouvernant et autres cas, données, puis CHARGES → SOLLICITATIONS → CONTRAINTES → FLÈCHE →
     TAUX, chaque taux sous sa contrainte), 2 · MAIN COURANTE, 3 · BARREAUX, 4 · ANCRAGE
     (soudure, ancrages — efforts, résistances et taux, platine en flexion) ; le résultat de
     chaque formule est CALÉ À DROITE de la colonne ; le RÉCAPITULATIF ; la CONCLUSION avec le
     cas gouvernant et la masse ; identification ; l'ancienne prose a disparu.
  5. DESSINS peints depuis les MÊMES scènes que l'écran : élévation (« M1 », « L = 3 600 »)
     et plan (« L₁ ») en page 1 ; platine en plan, coupe sur la fixation et coupe A-A en page 2 ;
     AUCUN texte de dessin sous 6 pt, aucun qui en touche un autre ou sorte de sa vue (lot DH,
     étape 5) ; le cartouche porte l'échelle et les limites composées.
  6. PAGE 2 : DÉTAILS ET MÉTHODE — les montants un à un avec leur cas, la section et la
     BIBLIOTHÈQUE (le plus léger qui tient), la soudure (vue et formules du module Soudures),
     les sections de ``methode.py`` de la méthode choisie (un fragment de chaque, pas celui de
     l'autre méthode), les références, le cartouche.
  7. VARIANTES : Eurocode (γ_Q, f_y/γ_M0, efforts de calcul, soudé sur plat, fournisseur) ;
     murale (console C…, R_v = q_v·s_trib, M = R_v·e, cas 2) ; main courante continue (k_M) ;
     U (en U, 1,20 m + 0,90 m, fin ancrée dans le mur, angle, boulons M12, F_t,Rd/γ_F, virgules
     françaises dans la note du moteur) ; scellé (sous-titre sans « sur montants » doublé) ;
     cumul en mode P (cas 1 + 2, P = 1,2 kN) ; section libre (Caisson, C8).

Lancement : python3 tests/test_garde_corps_note.py (depuis la racine).
"""
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier import etiquettes as ETQ  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import rapport as RP  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import methode as MT  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from outils_notes import juge_dessins as JD  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def texte(pdf: bytes, page: int = 0) -> str:
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return doc[page].get_text()


def mots(pdf: bytes, page: int = 0):
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return doc[page].get_text("words")


def norm(s: str) -> str:
    return " ".join(s.replace(" ", " ").split())


def serre(s: str) -> str:
    return norm(s).replace(" ", "")


def plat(s: str) -> str:
    """Comme ``serre``, les indices aplatis : « q_h » du texte source se lit « qh » une fois composé."""
    return serre(s).replace("_", "")


def cas(nom="Garde-corps 1", type_="barreaudage", **kw):
    c = ET.nouveau_cas(nom, type_)
    for k, v in kw.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


ET_ = ET.nouvel_etat()
INFOS = {"nom_projet": "Résidence des Tilleuls", "partie": "Balcons", "indice": "B"}

# ================================================================
print("\n=== 1. Forme : deux pages, aucun débordement, seize cas ===")
CAS = [("défaut", cas()),
       ("L lisses continue", cas("L", "lisses", geometrie={"forme": "L"}, montant={"section": {"nom": "RHS 60x40x3"}}, lisse={"appuis": "continue"})),
       ("U plat boulons", cas("U", "barreaudage", geometrie={"forme": "U", "fin": "mur", "troncons": [{"L": 2100, "s_max": 1200, "entraxes": [1200, 900]}, {"L": 1500, "s_max": 1000, "entraxes": []},
                                                                                                      {"L": 2000, "s_max": 1000, "entraxes": []}]},
                              montant={"section": {"nom": "Plat 60x12"}}, fixation={"ancrage": {**FX.fixation_defaut()["ancrage"], "type": "boulon"}})),
       ("murale", cas("mur", "murale")),
       ("eurocode soudé C5", cas("EC", "panneau", methode={"mode": "eurocode"}, fixation={"type": "soudee"}, charges={"categorie": "C5"})),
       ("scellé", cas("scellé", "main_courante", fixation={"type": "scellee"})),
       ("cumul P", cas("P", charges={"mode": "P", "P": 1.2, "cumul": True})),
       ("section libre", cas("libre", montant={"section": {"famille": "CAISSON", "dims": {"h": 60, "b": 40, "t": 3}}})),
       ("latéral", cas("latéral", fixation={"type": "laterale"})),
       ("latéral L plat boulons", cas("latéral L", geometrie={"forme": "L"}, montant={"section": {"nom": "Plat 60x12"}},
                                      fixation={"type": "laterale", "platine": {"bp": 200.0, "lp": 160.0, "tp": 10.0, "d_h": 60.0},
                                                "ancrage": {**FX.fixation_defaut()["ancrage"], "type": "boulon", "ex": 140.0, "ey": 90.0}})),
       # (27/12/2026, réunion de l'étape 5 — trouvé par la garde des textes des dessins au corpus entier) un U sur fixation latérale :
       # l'élévation et le plan se partagent la première colonne, et le plan s'y imprimait à 5,45 pt (5,47 à l'ELS)
       ("U latéral eurocode", cas("U lat", geometrie={"forme": "U"}, fixation={"type": "laterale"}, methode={"mode": "eurocode"})),
       ("U latéral", cas("U lat", geometrie={"forme": "U"}, fixation={"type": "laterale"})),
       # … le même à lisses : la vue en plan ne se lit pas dans son partage (5,99 pt), elle reçoit la place qu'il lui faut ; et un U de
       # 36 m, un montant par mètre : ni l'élévation ni le plan ne se lisent dans la colonne, le bloc passe en page de suite
       ("U lisses latéral", cas("U lisses", "lisses", geometrie={"forme": "U"}, fixation={"type": "laterale"})),
       ("U de 36 m", cas("U 36 m", geometrie={"forme": "U", "troncons": [{"L": 12000, "s_max": 1000, "entraxes": []} for _ in range(3)]})),
       ("sans montant", cas("loggia", geometrie={"debut": "mur", "fin": "mur", "troncons": [{"L": 2500, "s_max": 3000, "entraxes": []}, {"L": 2400, "s_max": 1000, "entraxes": []}, {"L": 3600, "s_max": 1000, "entraxes": []}]})),
       ("rampant industriel", cas("escalier", geometrie={"pente": 32.0}, charges={"categorie": "ind"}, methode={"fleche_mode": "mm", "fleche_val": 30.0}))]
PDF = {}
# (lot DH, étape 5, E2) les textes que le peintre des dessins pose, à leur taille imprimée : [(cas, texte, taille)]
POSES = []
_peindre = RP._peindre_texte
RP._peindre_texte = lambda c_, x, y, txt, police, taille, *a: (POSES.append((nom, txt, taille)), _peindre(c_, x, y, txt, police, taille, *a))[1]
VUES = {}
ESSAIS = {}                              # (27/12/2026) ce que la recherche de la taille d'une vue a coûté de compositions
_vue = NT._a_l_echelle


def _vue_comptee(composer, w, h, ecran):
    n = [0]
    rendu = _vue(lambda papier: (n.__setitem__(0, n[0] + 1), composer(papier))[1], w, h, ecran)
    ESSAIS[(nom, len(VUES))] = n[0]
    return VUES.setdefault((nom, len(VUES)), (rendu, w, h))[0]


NT._a_l_echelle = _vue_comptee
# (27/12/2026, réunion de l'étape 5) les vues PEINTES, par leur scène : la recherche de la place qu'il faut à une vue
# (``note.Calcul.besoin``) en compose d'autres, dans des places où elle ne se lit pas — elles ne sont jamais imprimées
PEINTES = set()
_scene = NT.peindre_scene
NT.peindre_scene = lambda d_, v_, *a, **k: (PEINTES.add(id(v_)), _scene(d_, v_, *a, **k))[1]
for nom, c in CAS:
    t0 = time.process_time()             # (le temps du calcul, pas celui d'une machine chargée)
    pdf = NT.generer_note(ET_, c, INFOS)
    dt = time.process_time() - t0
    PDF[nom] = pdf
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    # (le harnais suit — audit du 28/11/2026) la note dit plus : le déversement des barreaux plats (GC-13), la soudure d'un plat d'angle
    # par ses cordons (GC-04), une ligne d'efforts par pièce de la fixation quand elles gouvernent sous deux cas (GC-10, GC-E08) —
    # une colonne qui ne tient plus passe en PAGE DE SUITE (page 3, le mécanisme du 09/11/2026), jamais tronquée
    chk(f"{nom} : 2 pages A4 paysage (3 avec une page de suite : {NT.derniers_reports or 'aucune'}), sans débordement (variante {NT.derniere_variante}), {dt:.1f} s",
        doc.page_count == (3 if NT.derniers_reports else 2) and all(abs(p.rect.width - 841.9) < 1 and abs(p.rect.height - 595.3) < 1 for p in doc) and not NT.derniers_avertissements and dt < {"défaut": 4.5, "U de 36 m": 12.0}.get(nom, 2.5),
        f"pages {doc.page_count} ; avertissements {NT.derniers_avertissements} ; {dt:.1f} s")
RP._peindre_texte, NT._a_l_echelle, NT.peindre_scene = _peindre, _vue, _scene

# ================================================================
print("\n=== 2. Page 1 : les hypothèses d'abord ===")
p1 = norm(texte(PDF["défaut"], 0))
s1 = serre(texte(PDF["défaut"], 0))
# (le harnais suit, GC-13) les barreaux plats déversent : le Plat 30×8 gouverne à 78 % (avant : le montant M2, 64 %, flèche)
# (lot DH, étape 4, P9, 22/12/2026 — le harnais suit) les désignations écrites « Plat 30×8 », « RHS 50×25×2,5 » (K4.7 ;
# avant « Plat 30x8 », « RHS 50x25x2.5 ») ; le bandeau court « gouverne : Barreaux Plat 30×8 · … » (reliquat 23 ; avant
# « Barreaux · Plat 30x8 ») ; la limite de flèche de SA longueur « flèche ≤ H/100 (montants), L/100 (lisses, barreaux) » et
# « fadm = H/x » au montant (K6.2 ; avant « flèche ≤ L/100 », « fadm = L/x »)
# (second audit, 23/12/2026 — le harnais suit) la charge ponctuelle en tête n'est pas prise : « CONFORME » → « À VÉRIFIER »
chk("bandeau : À VÉRIFIER, η max 78 %, gouverne Barreaux Plat 30×8 · déversement · cas 3 · Qr seule, « Vérification à l'ELS » (jamais « du bureau »)",
    "ÀVÉRIFIER" in s1 and "CONFORME" not in s1 and "ηmax78%" in s1 and "gouverne : Barreaux Plat 30×8" in p1 and "déversement · cas 3 · Qr seule" in p1 and "Montant principal M2" in p1
    and "RHS 50×30×3" in p1 and "Vérification à l'ELS" in p1
    and "du bureau" not in p1.replace("usage du bureau", ""))
chk("titre : « Garde-corps — barreaudage vertical sur montants »", "barreaudage vertical sur montants" in p1)
chk("HYPOTHÈSES en tête de la première colonne, avant les charges et les dessins", "HYPOTHÈSES" in s1 and "CHARGES—" in s1 and "DESSINS—" in s1
    and s1.index("HYPOTHÈSES") < s1.index("CHARGES—") < s1.index("DESSINS—"))
chk("hypothèses en lignes « libellé · valeur » : GARDE-CORPS (droit, 3,60 m en 4 travées de 0,90 m, 5 montants), HAUTEUR H = 1100 mm, MONTANTS RHS 50×30×3",
    "GARDE-CORPSBarreaudagevertical·droit:3,60men4travéesde0,90m·5montants" in s1 and "HAUTEURH=1100mmau-dessusdelaplatine" in s1 and "MONTANTSRHS50×30×3" in s1)
chk("… MAIN COURANTE (portée 900 mm, sur deux appuis), BARREAUX (Plat 30×8, eb = 110 mm, portée 950 mm déduite de H, hbas), LISSE BASSE non calculée",
    "MAINCOURANTERHS50×30×3·portée900mm,surdeuxappuis(unetravée)" in s1 and "BARREAUXPlat30×8·eb=110mm·portée950mm,déduitedeH,hbas=100mmetdessections" in s1
    and "LISSEBASSERHS50×25×2,5(froid)(noncalculée)" in s1)
chk("… ACIER (S235, fy = 235, fu = 360, E = 210 000), VÉRIFICATION (à l'ELS, charges de service sans coefficient, σ ≤ σadm = fy/1,5 = 156,7, τ ≤ τadm = σadm/√3 = 90,5, "
    "σeq = √(σ² + 3τ²) ≤ σadm, flèche ≤ H/100 (montants), L/100 (lisses, barreaux), k = 100, γF = 1,5) — pas de ligne « méthode », plus de 160 ni de 90",
    "ACIERS235·fy=235N/mm²·fu=360N/mm²·E=210000N/mm²" in s1 and "MÉTHODE" not in s1
    and "VÉRIFICATIONàl'ELS,chargesdeservicesanscoefficient:σ≤σadm=fy/1,5=156,7N/mm²·τ≤τadm=σadm/3=90,5N/mm²·σeq=σ2+3τ2≤σadm·flèche≤H/100(montants),L/100(lisses,barreaux)·soudurek=100kg/(mm·cm)·ancrages:résistancesdecalcul/γF=1,5" in s1
    and "=160N/mm²" not in s1 and "=90N/mm²" not in s1)
# (la suite suit, audit du 23/12/2026, CORN-14) le trou de la platine, tiré du nom de la cheville, s'écrit à côté : « M12, trou de 14 mm »
chk("… FIXATION : platine boulonnée, cordon a = 4 mm, platine 150 × 150 × 10, 2 × 2 chevilles M12, trou de 14 mm, ex = 100, ey = 100",
    "FIXATIONplatineboulonnée·soudurecordond'anglea=4mm·platine150×150×10mm·2×2chevillesM12,troude14mm(NRd9kN,VRd12kN),rangéesàex=100mm,ey=100mm" in s1)
chk("tableau des QUATRE CHARGES : le symbole et la valeur sur la première ligne, le nom DESSOUS, l'origine en dessous",
    "qh 0,50 kN/m charge linéaire horizontale sur la main courante A · habitation — Tab. 6.12 EN 1991-1-1, valeur recommandée" in p1
    # (second audit, 23/12/2026 — suit : « Qkv, à confirmer » était le nom d'une charge ponctuelle, et « Qkh,2 » s'écrit Qk,h2)
    and "qv 0,50 kN/m charge linéaire verticale sur la main courante usage du bureau" in p1 and "Qkv" not in p1
    and "Qr 0,50 kN charge ponctuelle horizontale sur le remplissage NBN B 03-004 : Qk,h2" in p1
    and "qr 0,50 kN/m² pression horizontale répartie sur le remplissage usage du bureau" in p1 and "quatrecasdecharge" in s1)
chk("la règle des cas : les quatre charges agissent SÉPARÉMENT, chaque élément est vérifié sous chaque cas, le pire gouverne",
    "agissent SÉPARÉMENT" in p1 and "le pire gouverne" in p1)

# ================================================================
print("\n=== 3. Les symboles sont composés ===")
def spans(pdf: bytes, page: int, taille_min: float):
    """Les textes de la page composés à ``taille_min`` points ou plus (les cotes des dessins sont plus petites)."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    return [sp["text"] for b in doc[page].get_text("dict")["blocks"] for l in b.get("lines", []) for sp in l["spans"] if sp["size"] >= taille_min]


p2 = norm(texte(PDF["défaut"], 1))
s2 = serre(texte(PDF["défaut"], 1))
bruts1 = [t for t in spans(PDF["défaut"], 0, 0.0) if "_" in t]
chk("aucun symbole brut (« q_h », « W_el », « s_trib », « σ_adm », « e_x »…) dans le texte de la page 1, cotes des dessins comprises",
    not bruts1, str(bruts1)[:200])
chk("… ni dans la prose de méthode de la page 2 : « M/W_el », « ±e_x/2 », « b_eff·t_p² », « A_v », « N_t » sont composés jusque dans les mots",
    all(k not in p2 for k in ("W_el", "e_x/2", "b_eff", "A_v", "N_t", "l_p ;", "γ_F", "h_p/2")))
chk("les indices sont posés en vrai : « P1 = qh·strib », « σ = M1/Wel,y », « ηf = f/fadm »", "P1 = qh·strib" in p1 and "σ = M1/Wel,y" in p1 and "ηf = f/fadm" in p1)

# ================================================================
print("\n=== 4. Page 1 : le calcul élément par élément, dans l'ordre de lecture ===")
chk("1 · MONTANT M2 — RHS 50×30×3, pastille η 64 %, « Gouverne : cas 1 · qh seule · autres cas : cas 2 · qv seule (1 %) », données H et strib",
    "η64%1·MONTANTM2—RHS50×30×3" in s1 and "Gouverne : cas 1 · qh seule · autres cas : cas 2 · qv seule (1 %)" in p1 and "H = 1 100 mm · strib = 900 mm · console encastrée en pied" in p1)
i_m = s1.index("1·MONTANTM2")
i_l = s1.index("2·MAINCOURANTE")
bloc_m = s1[i_m:i_l]
chk("… ses groupes dans l'ordre CHARGES → SOLLICITATIONS → CONTRAINTES → FLÈCHE → TAUX",
    all(k in bloc_m for k in ("CHARGES", "SOLLICITATIONS", "CONTRAINTES", "FLÈCHE", "TAUX"))
    and bloc_m.index("CHARGES") < bloc_m.index("SOLLICITATIONS") < bloc_m.index("CONTRAINTES") < bloc_m.index("FLÈCHE") < bloc_m.index("TAUX"))
chk("… formules développées : P1 = qh·strib = 0,5 × 900/10³ = 0,45 kN, M1 = P1·H = 0,495 kN·m, σ = 91,2 N/mm², f = P1·H³/(3·E·Iy) = 7,01 mm, η = max(ητ ; ηeq ; ηf) = 63,7 %",
    # (lot DH, étape 5, S3 points 7 et 10 — le harnais SUIT : les milliers des formules à l'espace fine, « 1100/10³ », « 5425 »,
    # « 210000 » ; un résultat garde trois chiffres utiles, « Mh = 0,051 kN·m », le nombre que la ligne suivante reprend ; les
    # arguments d'un max se séparent par « ; », la virgule est décimale : avant, « max 0,0183, 0,5827, 0,6373 »)
    "P1 = qh·strib = 0,5 × 900/103 = 0,45 kN" in p1 and "M1 = P1·H = 0,45 × 1 100/103 = 0,495 kN·m" in p1 and "σ = M1/Wel,y = 0,495 × 106/5 425 = 91,2 N/mm²" in p1
    and "f = P1·H3/ 3·E·Iy = 0,45 × 103 × 1 1003/ 3 × 210 000 × 135 622 = 7,01 mm" in p1 and "η = max ητ ; ηeq ; ηf = max 0,0183 ; 0,5827 ; 0,6373 = 63,7 %" in p1)
chk("… chaque taux SOUS sa contrainte : σ, τ, ητ = τ/τadm = 1,66/90,5, σeq = √(σ² + 3τ²) = 91,3, ηeq = σeq/σadm = 91,3/156,7 = 58,3 % (pas de ησ : σeq ≥ σ, même limite), "
    "puis f, fadm, ηf, puis η",
    bloc_m.index("σ=M1/Wel,y") < bloc_m.index("τ=V/Av") < bloc_m.index("ητ=τ/τadm=1,66/90,5=1,8%") < bloc_m.index("σeq=σ2+3·τ2=91,22+3×1,662=91,3N/mm²")
    < bloc_m.index("ηeq=σeq/σadm=91,3/156,7=58,3%") < bloc_m.index("f=P1·H3") < bloc_m.index("fadm=H/x=1100/100=11mm") < bloc_m.index("ηf=f/fadm=7,01/11=63,7%")
    < bloc_m.index("η=maxητ;ηeq;ηf") and "ησ=" not in bloc_m and "/160" not in s1)
w1 = mots(PDF["défaut"], 0)
y_p1 = next((w[1] for w in w1 if w[4] == "P1"), None)
x_res = max((w[2] for w in w1 if y_p1 is not None and abs(w[1] - y_p1) < 2.5 and w[4] == "kN"), default=0.0)
y_eta = next((w[1] for w in w1 if w[4] == "ηeq"), None)
x_eta = max((w[2] for w in w1 if y_eta is not None and abs(w[1] - y_eta) < 2.5 and w[4] == "%"), default=0.0)
chk("… la valeur « = 0,45 kN » suit le calcul sur la ligne (x < 480 pt) ; seul le taux « = 58,3 % » est calé à droite de la colonne 2 (x ≥ 555 pt)",
    y_p1 is not None and 0 < x_res < 480.0 and y_eta is not None and x_eta >= 555.0, f"x1 valeur = {x_res:.0f}, x1 taux = {x_eta:.0f}")
chk("2 · MAIN COURANTE — RHS 50×30×3, η 8 %, L = 900 mm sur deux appuis, Mh = qh·L²/8, σ = Mh/Wel,z, f = 5·qh·L⁴/(384·E·Iz)",
    "η8%2·MAINCOURANTE—RHS50×30×3" in s1 and "L = 900 mm (l'entraxe le plus grand) · sur deux appuis (une travée)" in p1 and "Mh = qh·L2/8 = 0,5 × 9002/8/106 = 0,0506 kN·m" in p1
    and "σ = Mh/Wel,z" in p1 and "L4/ 384·E·Iz" in p1)
chk("3 · BARREAUX — Plat 30×8, η 78 % (déversement, GC-13 : 99/(0,811 × 156,7) ; 63 % avant, σ_eq seule), L = 950 mm, eb = 110 mm, M = Qr·L/4, Mcr, λLT, f = Qr·L³/(48·E·I)",
    "η78%3·BARREAUX—Plat30×8" in s1 and "L = 950 mm · eb = 110 mm · sur deux appuis" in p1 and "Mcr = C1·π/L·" in p1 and "= 1,358 kN·m" in p1
    and "ηLT = σ/ χLT·σadm = 99/ 0,811 × 156,7 = 77,9 %" in p1
    and "M = Qr·L/4 = 0,5 × 950/4/103 = 0,1187 kN·m" in p1 and "L3/ 48·E·I" in p1)
# (03/12/2026, constat 3 du cahier — le harnais suit : les coins du tube soudé sont EXACTS, quatre quarts de cercle au lieu
# de seize cordes : 233,2/392,4 = 59,4 % → 232,5/392,4 = 59,3 %)
chk("4 · ANCRAGE — platine boulonnée, η 59 %, le cas et les efforts en pied (virgules françaises), SOUDURE — C6, θ = 270,0°, DÉTAIL P. 2 (K2.6 : avant « C6 DU MODULE SOUDURES, Θ »), η = |f|/Fadm = 59,3 %",
    # (la suite suit, audit du 23/12/2026) la nature des efforts en un mot, « (service) » au lieu de « (efforts de service) » : la ligne tient
    "η59%4·ANCRAGE—platineboulonnée" in s1 and "Gouverne : cas 1 · qh seule · en pied du montant M2 : N = 0,00 kN, V = 0,45 kN, M = 0,495 kN·m (service)" in p1
    # (le harnais suit, GC-01 / GC-10) la fixation est vérifiée sur chaque montant : la ligne nomme celui qui gouverne (M2)
    and "SOUDURE—C6,θ=270,0°,DÉTAILP.2" in s1 and "MODULE" not in s1 and "η = |f|/Fadm = 232,5/392,4 = 59,3 %" in p1)
i_a = s1.index("4·ANCRAGE")
bloc_a = s1[i_a:]
# (la suite suit, audit du 23/12/2026, CORN-01) les ailes de la platine s'écrivent sous σp (σailes = √3·M/(bp·tp²) = 57,2 N/mm²) et gouvernent :
# treq = √(√3·M/(bp·σadm)) = 6,0 mm (avant 5,9, de face), ηailes = 36,5 % (avant ηp = 54,1/156,7 = 34,5 %)
chk("… puis ANCRAGES — EFFORTS (z, Z, Ft = Z/n, Fv), ANCRAGES — RÉSISTANCES ET TAUX (NRd/γF, ηinter, ηt), PLATINE EN FLEXION, AILES EN TORSION (m, beff, Mp, σp, σailes, treq, ηailes), "
    "dans cet ordre",
    bloc_a.index("SOUDURE—") < bloc_a.index("ANCRAGES—EFFORTS") < bloc_a.index("ANCRAGES—RÉSISTANCESETTAUX") < bloc_a.index("PLATINEENFLEXION")
    and all(k in p1 for k in ("z = ex/2 + hp/2 = 100/2 + 50/2 = 75 mm", "Ft = Z/n = 6,6/2 = 3,3 kN", "NRd/γF = 6 kN", "σp = 6·Mp/ beff·t2p = 6 × 0,1351 × 106/ 150 × 102 = 54,1 N/mm²", "ηailes = σailes/σadm = 57,2/156,7 = 36,5 %"))
    and "PLATINEENFLEXION,AILESENTORSION" in bloc_a and "σailes=3·M/bp·t2p=3×0,495×106/150×102=57,2N/mm²" in bloc_a and "treq=√3·M/bp·σadm=" in bloc_a and "σlim" not in p1)
chk("l'ordre 1, 2, 3, 4 est celui de la lecture", s1.index("1·MONTANT") < s1.index("2·MAINCOURANTE") < s1.index("3·BARREAUX") < s1.index("4·ANCRAGE"))
chk("RÉCAPITULATIF : montant, main courante, barreaux, soudure, chevilles (sans la parenthèse des résistances), platine, chacun avec son cas", "RÉCAPITULATIF" in s1
    # (la suite suit, CORN-01) le critère qui gouverne la platine : « torsion » (de ses ailes), avant « flexion »
    and all(k in p1 for k in ("Main courante · RHS 50×30×3", "Barreaux · Plat 30×8", "Soudure · cordon d'angle a = 4 mm", "Ancrages · 2 × 2 chevilles M12", "Platine 150 × 150 × 10 · torsion"))
    and "Chevilles / boulons" not in p1 and p1.count("qh seule") >= 7 and "3 · Qr seule" in p1)
chk("CONCLUSION : taux maximal 78 % (GC-13 : les barreaux au déversement), le cas gouvernant, porte les charges, masse indicative", "CONCLUSION" in s1 and "Taux maximal 78 %" in p1
    and "(déversement, cas 3 · Qr seule)" in p1
    and "porte les charges" in p1 and "Masse indicative" in p1)
chk("l'ancienne prose a disparu : plus de « Autres cas : », de phrase « Console encastrée en pied, hauteur », de paragraphe de notations ni de « Platine rigide »",
    "Autres cas :" not in p1 and "Console encastrée en pied, hauteur" not in p1 and "traction de la rangée de chevilles tendue" not in p1 and "Platine rigide" not in p1 and "CRITÈRES" not in s1)
chk("identification : projet, partie, indice B", "Résidence des Tilleuls" in p1 and "Balcons" in p1 and "indice B" in p1)

# ================================================================
print("\n=== 5. Dessins peints ===")
# (lot DH, étape 5, E2 — le harnais suit, réponse du propriétaire du 19/12/2026 : « textes lisibles à l'impression, placés sans
# chevauchement ») l'élévation prend toute la largeur de sa colonne, le plan dessous ; la coupe A-A est en page 2 ; les symboles des
# dessins ont leur indice (avant : « e_x = 100 », « h_p 50 », imprimés à 3 pt)
# (lot DH, étape 5, S3 point 10 — le harnais SUIT : les cotes aussi écrivent leurs milliers, « L = 3 600 », avant « L = 3600 »)
chk("page 1 : élévation (M1, L = 3 600, H = 1 100) et vue en plan (L₁) ; la coupe A-A est annoncée en page 2",
    all(k in p1 for k in ("Élévation", "M1", "L = 3 600", "H = 1 100", "Vue en plan")) and "L₁" in p1 and "Coupe A-A" not in p1 and "(coupeA-Aetdétailsp.2)" in s1)
chk("page 2 : platine en plan (ex = 100, lp = 150, bp = 150), coupe sur la fixation (a 4, tp 10, hp = 50), coupe A-A (main courante, montant, lisse basse)",
    all(k in p2 for k in ("ex = 100", "lp = 150", "bp = 150", "a 4", "tp 10", "hp = 50", "RHS 50×30×3 · main courante", "RHS 50×30×3 · montant", "· lisse basse"))
    and "COUPEA-A" in s2)
petits = sorted((round(t, 2), n, txt) for n, txt, t in POSES if t < 6.0)
chk("le plancher d'une vue de la note est celui que la garde des dessins mesure (note.TEXTE_MINI = juge_dessins.PLUS_PETIT)",
    NT.TEXTE_MINI == JD.PLUS_PETIT["garde_corps"] <= 0.985 * NT.TEXTE_DESSIN, (NT.TEXTE_MINI, JD.PLUS_PETIT["garde_corps"]))
chk(f"aucun texte de dessin sous 6 pt dans les {len(CAS)} notes (le plus petit de {len(POSES)} : {min(t for _n, _x, t in POSES):.2f} pt ; avant : 3,0 pt)",
    not petits and len(POSES) > 600, petits[:6])
chk("aucun symbole brut dans les dessins (« q_h », « e_x ») : chacun a son indice", not [x for n_ in PDF for pg in (0, 1) for x in spans(PDF[n_], pg, 0.0) if re.search(r"[A-Za-zα-ω]_[A-Za-z0-9]", x)
                                                                                         and n_ not in ("latéral", "latéral L plat boulons")])
touche, dehors, essais = [], [], []
for (n_, _i), ((v, hz, imprime), w, h) in VUES.items():
    if id(v) not in PEINTES:
        essais.append((n_, v.aria[:30], round(imprime, 2)))
        continue
    pt = min((w - 2 * NT.MARGE_VUE) / v.viewbox[2], (hz - 2 * NT.MARGE_VUE) / v.viewbox[3])
    lg = RP.largeur_note(pt)
    touche += [(n_, v.aria[:30], x) for x in ETQ.chevauchements(v, lg, pt)]
    dehors += [(n_, v.aria[:30], x) for x in ETQ.hors_de_la_vue(v, lg)] + ([(n_, v.aria[:30], "plus haute que sa place", hz, h)] if hz > h + 0.01 else [])
chk(f"les {len(VUES) - len(essais)} vues PEINTES de ces notes ({len(essais)} autres composées à l'essai, jamais imprimées) : aucun texte n'en touche un autre, aucun ne sort de sa vue, aucune ne dépasse sa place",
    not touche and not dehors and len(VUES) - len(essais) > 60, (touche[:4], dehors[:4]))
# (27/12/2026) … et une vue que la recherche de place a REFUSÉE (sous ``TEXTE_MINI``) n'est jamais peinte : c'est le défaut
# que la garde des dessins a trouvé sur le corpus entier — la vue en plan d'un garde-corps en U à 5,45 pt
refusees = sorted({n_ for n_, _a, i_ in essais if i_ < NT.TEXTE_MINI})
chk("aucune vue peinte n'imprime ses textes sous note.TEXTE_MINI (la vue en plan d'un U en fixation latérale était peinte à 5,45 pt)",
    not [(n_, v.aria[:30], round(i_, 2)) for (n_, _i), ((v, _hz, i_), _w, _h) in VUES.items() if id(v) in PEINTES and i_ < NT.TEXTE_MINI],
    [(n_, v.aria[:30], round(i_, 2)) for (n_, _i), ((v, _hz, i_), _w, _h) in VUES.items() if id(v) in PEINTES and i_ < NT.TEXTE_MINI][:4])
# … la recherche d'une taille s'arrête à son SOMMET (``note.PLUS_GRAND``) : le U en fixation latérale se lit dans son PREMIER
# partage (avant : 5,47 pt après 54 compositions, la recherche était passée à côté de 6,08 pt), et aucune recherche ne court
chk(f"le plan d'un U en fixation latérale se lit dans son premier partage : aucune place refusée ; les refusées : {refusees}",
    refusees == ["U de 36 m", "U lisses latéral"], refusees)
chk(f"aucune recherche de taille ne dépasse 45 compositions (la plus longue : {max(ESSAIS.values())} ; avant la borne : 62, et une vue de 585 037 × 770 582)",
    max(ESSAIS.values()) <= 45, sorted(ESSAIS.items(), key=lambda e: -e[1])[:3])
chk("« U lisses latéral » : le partage refusé, la vue en plan reçoit la place qu'il lui faut — deux pages, rien en page de suite",
    pymupdf.open(stream=PDF["U lisses latéral"], filetype="pdf").page_count == 2)
chk("« U de 36 m » : ni l'élévation ni le plan ne se lisent dans la colonne — les dessins passent en page de suite, à leur grandeur",
    pymupdf.open(stream=PDF["U de 36 m"], filetype="pdf").page_count == 3 and "DESSINS" in serre(texte(PDF["U de 36 m"], 2)))
chk("le cartouche porte l'échelle « 1:n (élévation) » (reliquat 22 : avant « ÉCHELLE DE L'ÉLÉVATION », hors de sa case), la date, l'indice, le type, la méthode et ses limites composées (σadm = fy/1,5 = 156,7 · τadm 90,5, fy 235)",
    "1:" in p2 and "indice B" in p2 and "Barreaudage vertical" in p2 and "ÉCHELLE" in s2 and "(élévation)" in p2 and "ÉCHELLEDEL'ÉLÉVATION" not in s2 and "σadm = fy/1,5 = 156,7 · τadm 90,5" in p2 and "fy 235 N/mm² · fu 360" in p2)

# ================================================================
print("\n=== 6. Page 2 : détails et méthode ===")
chk("titre DÉTAILS ET MÉTHODE, les références en section de la colonne Méthode (plus de ligne tronquée en tête)",
    # (second audit, 23/12/2026 — suit) « §2.2 » : la charge d'exploitation est une action libre, posée sur les travées les plus défavorables
    "DÉTAILSETMÉTHODE" in s2 and "RÉFÉRENCES" in s2 and "EN 1991-1-1 §2.2, §6.4, Tab. 6.12" in p2 and "Références :" not in p2 and "…" not in p2.split("MODÈLE")[0][-200:])
chk("MONTANTS UN À UN : M1 à M5, strib 450 / 900, P 0,23 / 0,45, cas 1 · qh seule, η 32 % / 64 %", "MONTANTSUNÀUN" in s2 and "M5" in p2 and "450" in p2 and "0,45" in p2
    and "32 %" in p2 and "64 %" in p2 and "1 · qh seule" in p2)
chk("SECTION ET BIBLIOTHÈQUE : le plus léger qui tient (CHS 48,3×2,5), la section retenue, kg/m", "BIBLIOTHÈQUE" in s2 and "CHS 48,3×2,5" in p2 and "le plus léger qui tient" in p2
    and "RHS 50×30×3" in p2 and "kg/m" in p2)
chk("la soudure : vue peinte (« RHS 50×30×3 sur platine ») et formules du module Soudures par groupe (GROUPE DE CORDONS, POINT GOUVERNANT, CRITÈRE : Aw, |f|, τadm = k·g/10)",
    "SOUDURESURLAPLATINE" in s2 and "sur platine" in p2 and s2.index("GROUPEDECORDONS") < s2.index("POINTGOUVERNANT") < s2.index("CRITÈRE")
    and "Aw = 2·a·leff" in p2 and "|f|" in p2 and "τadm = k·g/10" in p2)
els = MT.sections("els", "platine", False)
chk("les sections du cas par défaut : Modèle, Vérification à l'ELS, Ancrage, Hors périmètre — ni Eurocode ni Ancrage latéral",
    [s["titre"] for s in els] == ["Modèle", "Vérification à l'ELS", "Ancrage", "Hors périmètre"], str([s["titre"] for s in els]))
for sec in els:
    frag = plat(sec["paragraphes"][0][:70])
    chk(f"section « {sec['titre']} » : un fragment mot pour mot (symboles composés)", frag in plat(p2), frag[:50])
frag_ec = plat(MT.SECTIONS[2]["paragraphes"][0][:70])
chk("la section Eurocode n'est PAS imprimée en méthode ELS", frag_ec not in plat(p2))
chk("ni la section « Ancrage latéral »", plat([s for s in MT.SECTIONS if s["titre"] == "Ancrage latéral"][0]["paragraphes"][0][:70]) not in plat(p2))

# ================================================================
print("\n=== 7. Variantes ===")
pE = norm(texte(PDF["eurocode soudé C5"], 0)) + norm(texte(PDF["eurocode soudé C5"], 1))
chk("Eurocode : « vérification à l'ELU selon l'Eurocode », γQ, fy/γM0, catégorie C5 à 3 kN/m, soudé sur plat, panneau à justifier par le fournisseur, pas de 4 · ANCRAGE chevilles",
    "à l'ELU selon l'Eurocode" in pE and "γQ" in pE and "fy/γM0" in pE and "3,00 kN/m" in pE and "soudé sur un plat" in pE and "fournisseur" in pE and "3·PANNEAU" in serre(pE)
    and "Ft = Z/n = " not in pE and "σlim = fy/γM0 = 235/1 = 235 N/mm²" in pE)
chk("Eurocode : la section « Méthode ELS » n'est pas imprimée, la section « Eurocode » l'est", plat(MT.SECTIONS[1]["paragraphes"][0][:70]) not in plat(pE)
    and plat(MT.SECTIONS[2]["paragraphes"][0][:70]) in plat(pE))
pM = norm(texte(PDF["murale"], 0))
chk("murale : titre « main courante murale sur consoles », 1 · CONSOLE C…, Rv = qv·strib, M = Rv·e, cas 2 · qv seule, 2 · MAIN COURANTE",
    "main courante murale sur consoles" in pM and "1·CONSOLEC" in serre(pM) and "Rv = qv·strib" in pM and "M = Rv·e" in pM and "cas 2 · qv seule" in pM and "2·MAINCOURANTE" in serre(pM))
pL = norm(texte(PDF["L lisses continue"], 0))
# (second audit, 23/12/2026 — le harnais suit) k_M = 0,107 → 0,1206 : la charge sur les travées les plus défavorables, et la note le dit
chk("L, lisses, main courante continue : « en L », angle, 3 · LISSES INTERMÉDIAIRES, Mh = kM·qh·L², kM = 0,1206, continue sur plusieurs appuis, charge sur les travées les plus défavorables",
    "en L" in pL and "angle" in pL and "3·LISSESINTERMÉDIAIRES" in serre(pL) and "Mh = kM·qh·L2 = 0,1206" in pL and "kM = 0,1206" in pL and "continue sur plusieurs appuis" in pL
    and "travées, charge sur les plus défavorables" in pL and "flèche comme sur deux appuis (montants souples)" in pL)
# (le harnais suit) le bloc ANCRAGE de ce cas passe en page de suite (GC-04 : la soudure du plat d'angle par ses cordons) : le texte de
# toutes les pages
pU = " ".join(norm(texte(PDF["U plat boulons"], k)) for k in range(pymupdf.open(stream=PDF["U plat boulons"], filetype="pdf").page_count))
chk("U à entraxes saisis : « en U », travées de 1,20 m + 0,90 m, fin ancrée dans le mur, montant d'angle, boulons M12 8.8, Ft,Rd/γF, NON CONFORME, la note du moteur en virgules",
    "en U" in pU and "1,20 m + 0,90 m" in pU and "fin ancrée dans le mur" in pU and "angle" in pU and "M12" in pU and "Ft,Rd/γF" in pU and "NONCONFORME" in serre(pU)
    and "il reprend H = 0,25 kN et V = 0,25 kN" in pU)
pS = norm(texte(PDF["scellé"], 0))
chk("scellé, main courante seule : sous-titre « main courante seule sur montants » (pas « sur montants sur montants »), la fixation n'est pas vérifiée, sans remplissage, pas de 3 · ni de Ft",
    "main courante seule sur montants" in pS and "sur montants sur montants" not in pS and "n'est pas vérifiée" in pS and "sans remplissage" in pS
    and "3·BARREAUX" not in serre(pS) and "Ft = Z/n" not in pS)
pP = norm(texte(PDF["cumul P"], 0))
chk("cumul en mode P : P = 1,20 kN (saisie directe), cas 1 + 2 · qh et qv cumulées, σ = M1/Wel,y + N/A", "1,20 kN" in pP and "saisie directe" in pP
    and "cas 1 + 2 · qh et qv cumulées" in pP and "σ = M1/Wel,y + N/A" in pP)
pLib = norm(texte(PDF["section libre"], 0)) + norm(texte(PDF["section libre"], 1))
chk("section libre : « Caisson 60×40×3 », soudure C8", "Caisson 60×40×3" in pLib and "C8" in pLib)
pLat, sLat = norm(texte(PDF["latéral"], 0)), serre(texte(PDF["latéral"], 0))
chk("platine latérale : hypothèses (H au-dessus de la dalle, descente dh = 50, console de 1150 ; platine latérale 150 × 150 × 10, soudure le long de la platine, "
    "rangées à ex vertical, colonnes à ey), montant sur H + dh = 1100 + 50 = 1150, « 4 · ANCRAGE — platine latérale en nez de dalle », arrachement P, z = ex = 100 mm, Z = M/z + P/2, "
    "m = ey/2 − b/2 − …, tp = 10 mm, « Platine latérale 150 × 150 × 10 » au récapitulatif",
    "descente dh = 50 mm" in pLat and "console de 1 150 mm" in pLat and "platine latérale 150 × 150 × 10 mm" in pLat and "le long de la platine" in pLat
    # (lot DH, étape 4, Traitement — constat de relecture « écritures » 1, le harnais SUIT) la console du montant écrite par
    # ses lettres, H gardant la hauteur du garde-corps, courte : les hypothèses disent ce que sont H et dh (avant
    # « H = 1 150 mm (1 100 au-dessus de la dalle + … ) »)
    and "(vertical), colonnes à ey = 100 mm" in pLat and "H + dh = 1 100 + 50 = 1 150 mm" in pLat
    and "4·ANCRAGE—platinelatéraleennezdedalle" in sLat and "P = 0,45 kN (arrachement)" in pLat and "z = ex = 100 mm" in pLat and "Z = M/z + P/2" in pLat
    and "m=ey/2−b/2−0,8·a·2" in sLat and "tp = 10 mm" in pLat and "Platine latérale 150 × 150 × 10 · flexion" in pLat
    and "Ancrages · 2 × 2 chevilles M12" in pLat)
pLat2, sLat2 = norm(texte(PDF["latéral"], 1)), serre(texte(PDF["latéral"], 1))
chk("… page 2 : « DÉTAIL DE L'ANCRAGE — platine latérale : vue de face, coupe horizontale », les deux dessins (« 4 chevilles M12 · vue de face », « Coupe horizontale sur la fixation »), "
    "la soudure C8 par ses formules (deux cordons de 142 : Aw = 2·a·leff) et pas de dessin de soudure C8 ; la méthode « Ancrage latéral » (z = ex, Z = M/z + P/2) "
    "à la place de « Ancrage » (z = ex/2 + hp/2)",
    "DÉTAILDEL'ANCRAGE—platinelatérale:vuedeface,coupehorizontale" in sLat2 and "4 chevilles M12 · vue de face" in pLat2 and "Coupe horizontale sur la fixation" in pLat2
    and "Aw = 2·a·leff = 2 × 4 × 142" in pLat2 and "cordon gauche" not in pLat2
    and "ANCRAGELATÉRAL" in sLat2 and "z = ex, Z = M/z + P/2" in pLat2 and "z = ex/2 + hp/2" not in pLat2)
pSM, sSM = norm(texte(PDF["sans montant"], 0)), serre(texte(PDF["sans montant"], 0))
chk("sans montant : « aucun : la main courante porte de mur à mur », 1 · MAIN COURANTE porteuse sur L = 2500, 2 · BARREAUX, 3 · ANCRAGE — main courante ancrée dans les murs "
    "avec les réactions H et V de chaque mur, conclusion « ancrages aux murs à justifier »",
    "aucun : la main courante porte de mur à mur" in pSM and "1·MAINCOURANTE—RHS50×30×3" in sSM and "L = 2 500 mm de mur à mur" in pSM and "2·BARREAUX" in sSM
    and "3·ANCRAGE—maincouranteancréedanslesmurs" in sSM and "mur de début : H = 0,625 kN" in pSM and "mur de fin : H = 0,625 kN" in pSM
    and "V = 0,625 kN (vertical" in pSM and "ancrages aux murs à justifier" in pSM and "1·MONTANT" not in sSM)
pSM2 = norm(texte(PDF["sans montant"], 1))
chk("sans montant : titre « barreaudage vertical de mur à mur » (pas « sur montants »), pas de ligne NOTE qui répète les réactions des murs, "
    "page 2 sans section « Ancrage » (rien n'est fixé)",
    "Garde-corps — barreaudage vertical de mur à mur" in pSM and "sur montants" not in pSM and pSM.count("Ancrage de la main courante dans le mur") == 0
    and "Platine rigide" not in pSM2 and "ANCRAGE" not in serre(texte(PDF["sans montant"], 1)).replace("DÉTAILDEL'ANCRAGE", ""))
pRp, sRp = norm(texte(PDF["rampant industriel"], 0)), serre(texte(PDF["rampant industriel"], 0))
chk("rampant industriel : « rampant, pente 32° (entraxes mesurés suivant la pente) », qh = 0,30 kN/m d'origine EN ISO 14122-3 à confirmer, flèche ≤ 30 mm (fadm = 30 mm), « Élévation · rampant, pente 32°, entraxes suivant la pente »",
    "rampant, pente 32° (entraxes mesurés suivant la pente)" in pRp and "qh 0,30 kN/m charge linéaire horizontale sur la main courante plateforme industrielle (machines) — EN ISO 14122-3, 0,3 kN/m à confirmer" in pRp
    and "flèche≤30mm" in sRp and "fadm = 30 mm" in pRp and "Élévation" in pRp and "rampant, pente 32°, entraxes suivant la pente" in pRp)


# ================================================================
print("\n=== 9. Relecture 3.1 : conclusions, libellés, méthode ===")
pSc = norm(texte(PDF["scellé"], 0))
chk("scellé : la conclusion ne cite que ce qui est vérifié — « montant et main courante vérifiés (scellement à justifier séparément) » — et pas de ligne NOTE redondante",
    "montant et main courante vérifiés (scellement à justifier séparément)" in pSc and pSc.count("la fixation n'est pas vérifiée") == 2)
# (second audit, 23/12/2026 — suit) la lisse basse, qui porte alors de mur à mur, est dite non calculée
chk("sans montant : « main courante et barreaux vérifiés (ancrages aux murs à justifier ; lisse basse non calculée, elle porte de mur à mur) »",
    "main courante et barreaux vérifiés (ancrages aux murs à justifier ; lisse basse non calculée, elle porte de mur à mur)" in pSM)
chk("murale : « consoles, main courante et ancrage vérifiés », efforts « à la platine de la console »",
    "consoles, main courante et ancrage vérifiés" in pM and "à la platine de la console C2 : N = 0,00 kN" in pM)
# (le harnais suit, GC-01 / GC-10) la ligne des efforts nomme la console qui gouverne (C2)
pEC1 = norm(texte(PDF["eurocode soudé C5"], 0))
# (le contrôle suit, second audit du 23/12/2026 : les câbles, que le module ne calcule pas, ne sont plus dans le nom du panneau)
chk("Eurocode : « verre ou tôle » dans les hypothèses, « (verre, tôle) » au bloc 3 et dans la note du moteur (virgule décimale), σeq ≤ fy/γM0 dans la ligne Vérification",
    "verre ou tôle, justifié par son fournisseur" in pEC1 and "Remplissage en panneau (verre, tôle) : sa résistance sous Qr = 0,5 kN" in pEC1 and "câble" not in pEC1
    and "σeq=σ2+3τ2≤fy/γM0" in serre(texte(PDF["eurocode soudé C5"], 0)) and "0.5" not in pEC1)
# (le harnais suit, GC-01 : la soudure de M2, N = q_v·900 = 0,45 kN, gouverne ; GC-E08 : la platine garde le cas 1 seul, sans N — deux
# lignes d'efforts, GC-10) ; l'ancrage passe en page de suite : le texte de toutes les pages
pCP = " ".join(norm(texte(PDF["cumul P"], k)) for k in range(pymupdf.open(stream=PDF["cumul P"], filetype="pdf").page_count))
chk("cumul P : l'en-tête de l'ancrage nomme la compression de la soudure « N = 0,45 kN (compression) » et la platine sous le cas 1 seul (N = 0), le gouvernant est « Ancrages · 2 × 2 chevilles M12 »",
    "Soudure — gouverne : cas 1 + 2 · qh et qv cumulées · en pied du montant M2 : N = 0,45 kN (compression)" in pCP
    and "Platine — gouverne : cas 1 · qh seule · en pied du montant M1 : N = 0,00 kN" in pCP and "Ancrages · 2 × 2 chevilles M12" in pCP and "Chevilles / boulons" not in pCP)
pL2 = norm(texte(PDF["L lisses continue"], 1))
# (second audit, 23/12/2026 — le harnais suit) 0,125 / 0,100 / 0,107 → 0,125 / 0,1167 / 0,1206 (travées les plus défavorables)
chk("page 2 : coefficients des poutres continues en virgules (0,125 / 0,1167 / 0,1206), les lisses intermédiaires « h vertical … axe faible », la main courante murale et le sans montant dans le Modèle",
    "0,125 / 0,1167 / 0,1206" in pL2 and "0,107" not in pL2 and "0.125" not in pL2 and "posée h vertical comme la main courante" in pL2 and "Main courante murale" in pL2 and "Sans montant" in pL2)

# ================================================================
print("\n=== Lot A, deuxième passe (S6) : la limite commune est la plus faible, chaque élément à la sienne ===")
import contextlib  # noqa: E402


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def ctl_place(c) -> tuple:
    """(les pages, la plus petite taille PEINTE, la plus petite taille composée, la plus longue recherche) de la note du cas ``c``."""
    vues, peintes, plus_longue = [], set(), [0]
    vrai_e, vrai_p = NT._a_l_echelle, NT.peindre_scene

    def a_l_echelle(composer, w, h, ecran):
        n = [0]
        rendu = vrai_e(lambda papier: (n.__setitem__(0, n[0] + 1), composer(papier))[1], w, h, ecran)
        vues.append((id(rendu[0]), rendu[2]))
        plus_longue[0] = max(plus_longue[0], n[0])
        return rendu
    with mutant(NT, "_a_l_echelle", a_l_echelle), mutant(NT, "peindre_scene", lambda d_, v_, *a, **k: (peintes.add(id(v_)), vrai_p(d_, v_, *a, **k))[1]):
        pages = pymupdf.open(stream=NT.generer_note(ET_, c, INFOS), filetype="pdf").page_count
    return pages, min(i for v, i in vues if v in peintes), min(i for _v, i in vues), plus_longue[0]


print("\n=== La recherche d'une taille est bornée (27/12/2026, réunion de l'étape 5) ===")
u_lat, u_lisses = dict(CAS)["U latéral"], dict(CAS)["U lisses latéral"]
pl = ctl_place(u_lat)
chk(f"« U latéral » : deux pages, toutes ses vues composées se lisent ({pl[2]:.2f} pt au moins), {pl[3]} compositions au plus par recherche",
    pl[0] == 2 and pl[2] >= NT.TEXTE_MINI and pl[3] <= 45, pl)
with mutant(NT, "PLUS_GRAND", 1e9):
    pm = ctl_place(u_lat)
chk(f"mutation « recherche sans borne » : la vue en plan ne se lit plus dans son partage ({pm[2]:.2f} pt) et la recherche court ({pm[3]} compositions)",
    pm[2] < NT.TEXTE_MINI and pm[3] > 45, pm)
pl = ctl_place(u_lisses)
chk(f"« U lisses latéral » : le partage refusé ({pl[2]:.2f} pt), la place redonnée — peint à {pl[1]:.2f} pt, deux pages",
    pl[0] == 2 and pl[2] < NT.TEXTE_MINI <= pl[1], pl)
with mutant(NT.Calcul, "lisible", lambda self, cle, w, h: True):
    pm = ctl_place(u_lisses)
chk(f"mutation « toute place est bonne » (l'ancienne conduite) : la vue en plan est peinte à {pm[1]:.2f} pt, sous note.TEXTE_MINI",
    pm[1] < NT.TEXTE_MINI, pm)
with mutant(NT.Calcul, "besoin", lambda self, cle, w, h: None):
    pm = ctl_place(u_lisses)
chk(f"aucune place ne suffit (« besoin » forcé à None) : les vues gardent leur grandeur, la colonne déborde et la mise en page s'en charge — "
    f"rien n'est peint sous note.TEXTE_MINI ({pm[1]:.2f} pt, {pm[0]} pages ; avant : la vue restait dans son partage, à 5,99 pt)",
    pm[1] >= NT.TEXTE_MINI, pm)


def ctl_verification_note() -> bool:
    """La ligne « Vérification » d'une note dont le montant est un Plat 80x20 (f_y 225) et la main courante 235 : σ_adm =
    150 « (valeur la plus faible ; chaque élément à la sienne) », en ELS comme en Eurocode ; la page 2 dit σ_adm dérivée de
    la nuance ET de l'épaisseur ; la note par défaut (toutes les pièces à 235) n'a pas la parenthèse."""
    c = cas(montant={"section": {"nom": "Plat 80x20"}})
    t1, t2 = norm(texte(NT.generer_note(ET_, c, INFOS))), norm(texte(NT.generer_note(ET_, c, INFOS), 1))
    te = norm(texte(NT.generer_note(ET_, cas(montant={"section": {"nom": "Plat 80x20"}}, methode={"mode": "eurocode"}), INFOS)))
    t0 = norm(texte(NT.generer_note(ET_, cas(), INFOS)))
    return ("150,0 N/mm² (valeur la plus faible ; chaque élément à la sienne)" in t1 and "(valeur la plus faible ; chaque élément à la sienne)" in te
            and "dérivées de la nuance et de l'épaisseur de chaque pièce" in t2 and "valeur la plus faible" not in t0)


chk("S6 · note : « σ_adm = f_y/1,5 = 150,0 N/mm² (valeur la plus faible ; chaque élément à la sienne) » quand les pièces diffèrent ; "
    "page 2 : « dérivées de la nuance et de l'épaisseur de chaque pièce »", ctl_verification_note())
with mutant(ET, "texte_limite_commune", lambda ac: ""):
    chk("mutation « limite commune sans le dire » : le contrôle de la note rougit", not ctl_verification_note())

print("\n=== Lot A, troisième passe (E3) : la référence des f_y de la méthode ELS suit la nuance ===")
import inspect  # noqa: E402
import textwrap  # noqa: E402


def fonction_mutee(fn, avant: str, apres: str):
    """``fn`` réécrite d'UN remplacement dans SA source (mutation de SOURCE) ; « avant » doit y figurer une fois, sinon la
    mutation est périmée et la suite s'arrête."""
    src = textwrap.dedent(inspect.getsource(fn))
    if src.count(avant) != 1:
        raise AssertionError(f"mutation périmée : « {avant} » ({src.count(avant)} fois dans {fn.__name__})")
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src.replace(avant, apres), fn.__code__.co_filename, "exec"), ns)
    return ns[fn.__name__]


# NBN EN 1993-1-1 ANB:2018 : EN 10025-2 → tableau 3.3 ANB, EN 10025-3 (S355N, S460N) → 3.4 ANB ; tubes finis à chaud EN 10210-1
# → 3.8 ANB (JRH, J0H) et 3.9 ANB (NH) ; formés à froid EN 10219-1 → 3.10 ANB et 3.11 ANB — écrit ici à la main (l'oracle)
REF_ATTENDUE = {"S235": "tableau 3.3 ANB ; 3.8 et 3.10 ANB pour les tubes", "S355": "tableau 3.3 ANB ; 3.8 et 3.10 ANB pour les tubes",
                "S355 N/NL": "tableau 3.4 ANB ; 3.9 et 3.11 ANB pour les tubes", "S460 N/NL": "tableau 3.4 ANB ; 3.9 et 3.11 ANB pour les tubes"}


def ctl_reference_nuance() -> bool:
    """E3 : la page 2 d'une note ELS cite les tableaux de l'ANB de SA nuance — le tableau 3.4 ANB (et 3.9, 3.11 pour les
    tubes) pour le S355 N/NL et le S460 N/NL, le 3.3 ANB (3.8, 3.10) pour le S235 et le S355 ; jamais l'autre."""
    for n, ref in REF_ATTENDUE.items():
        p2 = plat(texte(NT.generer_note(ET_, cas(methode={"nuance": n}), INFOS), 1))
        autre = next(r for r in REF_ATTENDUE.values() if r != ref)
        if plat(f"chaque pièce ({ref}) : σ_adm = f_y/1,5") not in p2 or plat(autre) in p2:
            return False
    return True


chk("E3 · page 2 de la note ELS : « tableau 3.4 ANB ; 3.9 et 3.11 ANB pour les tubes » en S355 N/NL et S460 N/NL, "
    "« tableau 3.3 ANB ; 3.8 et 3.10 ANB » en S235 et S355", ctl_reference_nuance())
with mutant(MT, "sections", fonction_mutee(MT.sections, "reference_fy(nuance)", "reference_fy()")):
    chk("mutation de source « la référence ignore la nuance » (le défaut d'avant : tableau 3.3 ANB partout) : le contrôle rougit",
        not ctl_reference_nuance())

# lot B (brief v12 § 19.2) : l'EXEMPLE chiffré de la page 2 d'une note ELS suit la nuance (il restait celui du S235) —
# σ_adm = f_y/1,5 à la première bande d'épaisseur (16 mm), valeurs écrites ici à la main (l'oracle, tableaux 3.3 et 3.4 ANB)
EXEMPLE_ATTENDU = {"S235": ("156,7", "90,5"), "S355": ("236,7", "136,6"), "S460 N/NL": ("306,7", "177,1")}


def ctl_exemple_nuance() -> bool:
    """La page 2 d'une note ELS : « σ_adm = f_y/1,5 (306,7 N/mm² pour le S460 N/NL jusqu'à 16 mm), τ_adm = σ_adm/√3
    (177,1 N/mm²) » en S460 N/NL — jamais l'exemple d'une autre nuance."""
    for n, (sig, tau) in EXEMPLE_ATTENDU.items():
        p2 = plat(texte(NT.generer_note(ET_, cas(methode={"nuance": n}), INFOS), 1))
        if plat(f"({sig} N/mm² pour le {n} jusqu'à 16 mm), τ_adm = σ_adm/√3 ({tau} N/mm²)") not in p2:
            return False
        if any(plat(f"({s2} N/mm² pour le {n2}") in p2 for n2, (s2, _) in EXEMPLE_ATTENDU.items() if n2 != n):
            return False
    return True


chk("lot B · page 2 de la note ELS : l'exemple σ_adm suit la nuance (S460 N/NL : 306,7 N/mm², τ_adm 177,1 ; S355 : 236,7 ; "
    "S235 : 156,7)", ctl_exemple_nuance())
with mutant(MT, "sections", fonction_mutee(MT.sections, "exemple_els(nuance)", "exemple_els()")):
    chk("mutation de source « l'exemple reste celui du S235 » (le défaut d'avant) : le contrôle rougit", not ctl_exemple_nuance())

# (E7) les docs du garde-corps (COPIES NOMMÉES : un document ne lit pas le moteur) disent la règle de S6 et les valeurs de la
# table — σ_adm = f_y/1,5, f_y de la nuance ET de l'épaisseur de chaque pièce, 156,7 (S235) et 236,7 (S355) jusqu'à 16 mm
from acier import materiaux as MA  # noqa: E402


def lire_doc(nom: str) -> str:
    with open(os.path.join(RACINE, "docs", "acier", nom), encoding="utf-8") as f:
        return " ".join(f.read().split())


def ctl_docs_garde_corps(gc: str, etude: str) -> bool:
    """GARDE_CORPS.md (version 3.1 et tableau des deux méthodes) et GARDE_CORPS_ETUDE.md (P-12) : « jusqu'à 16 mm » et
    « l'épaisseur de chaque pièce » ; plus aucune valeur « pour le S235 » sans épaisseur ; les nombres sont ceux de la table."""
    s235, s355 = f"{MA.fy('S235', 16.0) / 1.5:.1f}".replace(".", ","), f"{MA.fy('S355', 16.0) / 1.5:.1f}".replace(".", ",")
    return (gc.count(f"({s235} N/mm² pour le S235 jusqu'à 16 mm)") == 2 and gc.count("de l'épaisseur de chaque pièce") >= 2
            and f"({s235} N/mm² pour le S235)" not in gc and "3.4 ANB pour le S355 N/NL" in gc
            and f"({s235} N/mm² pour le S235, {s355} pour le S355, jusqu'à 16 mm" in etude and "f_y de l'épaisseur de chaque" in etude
            and f"{s355} pour le S355)" not in etude)


GC_DOC, GC_ETUDE = lire_doc("GARDE_CORPS.md"), lire_doc("GARDE_CORPS_ETUDE.md")
chk("E7 · GARDE_CORPS.md et GARDE_CORPS_ETUDE.md : σ_adm = f_y/1,5 de la nuance ET de l'épaisseur de chaque pièce (156,7 / 236,7 "
    "jusqu'à 16 mm, la table)", ctl_docs_garde_corps(GC_DOC, GC_ETUDE))
chk("mutation « les docs d'avant » (« 156,7 N/mm² pour le S235 », « 236,7 pour le S355) ») : le contrôle des docs rougit",
    not ctl_docs_garde_corps(GC_DOC.replace(" jusqu'à 16 mm)", ")"), GC_ETUDE.replace("236,7 pour le S355, jusqu'à 16 mm", "236,7 pour le S355)")))

print("\n=== RS5 (07/12/2026) : le taux de la soudure s'écrit comme la carte des soudures (affichage.taux_texte) ===")


def taux_soudure_ecrits():
    """Les taux que la note du garde-corps fait écrire par ``taux_texte`` du module Soudures (la règle de sa carte : une
    décimale, deux quand l'arrondi cacherait le passage de 100 %), et le texte de sa page 1."""
    vus = []
    vraie = NT.FOS.taux_texte

    def espion(t, *a, **k):
        vus.append(t)
        return vraie(t, *a, **k)

    with mutant(NT.FOS, "taux_texte", espion):
        t1 = texte(NT.generer_note(ET_, cas(), INFOS))
    return vus, " ".join(t1.split())


vus_gc, t_gc = taux_soudure_ecrits()
chk("la note du garde-corps écrit le taux de sa soudure par la règle de la carte des soudures : « η = |f|/Fadm = 232,5/392,4 = 59,3 % »",
    any(NT.FOS.taux_texte(v) == "59,3 %" and abs(v - 232.5 / 392.4) < 5e-4 for v in vus_gc) and "η = |f|/Fadm = 232,5/392,4 = 59,3 %" in t_gc, vus_gc)
chk("la règle elle-même : 99,96 % reste « 99,96 % » et 100,04 % « 100,04 % » (avant, le kit écrivait « 100,0 % » pour les deux)",
    NT.FOS.taux_texte(0.9996) == "99,96 %" and NT.FOS.taux_texte(1.0004) == "100,04 %")
vraies_formules = NT.Note.formules
with mutant(NT.Note, "formules", lambda self, *a, **k: vraies_formules(self, *a, **dict(k, ecrire_taux=None))):   # le kit, comme avant
    vus_m, _ = taux_soudure_ecrits()
    chk("mutation « la soudure écrite par le kit » : le contrôle rougit", not vus_m, vus_m)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
