# -*- coding: utf-8 -*-
"""La note de calcul « Soudures » « à la main » (``acier/soudures/note.py``, spécification de l'écran § 17 ; RS5 partie 2,
07/12/2026 — le test SUIT la note refaite : avant, deux pages de tableaux et de schémas du kit) et le peintre SVG partagé
``ndc_pdf/svg.py``.

Chaque garantie rougit si on la retire (section 5 : les mutations) :
  1. FORME : la feuille d'un cas et ses annexes (deux pages ; une page de suite quand le tableau des points ne tient pas),
     A4 paysage, aucun débordement en taille normale — les gabarits C1 … C8, leurs variantes, les cas de la recette de
     l'écran, un refus, un verdict interrompu, une note sans charge ; moins de 2 s par note.
  2. LE C DU BUREAU : le titre EST la phrase de l'écran (R2) ; la pastille et la conclusion portent le même statut et le
     même taux ; le référentiel figé et « actions de calcul du groupe entier » ; les blocs 1 à 7 ; les nombres de la
     recette, formules substituées (A, G, I, J, Mz,G, bras, q direct, q moment, q, |q|, σ⊥, τ⊥, τ∥, σc, 19,8 %, 22,1 %) ;
     TOUS les ex æquo ; le vrai signe moins ; les annexes A1 (les neuf points), A2, A3 (les quatre lectures).
  3. LES AUTRES CAS : deux plats (½ par plat, total et par plat ; le refus ; les efforts de chaque plat), le montant CHS
     (élévation, My,G, ±X), la méthode du bureau, le doublon (sa raison et ses propositions, jamais « aucun cordon
     utile »), quatre ex æquo, la passe coupée en morceaux, une note v1 (sa convention d'origine en A2).
  4. LE SITE : la note du bouton « Note PDF » (le routeur) ; le η du PDF = le η de la carte ; A4, les autres cas.
  5. MUTATIONS : chaque garantie ci-dessus rougit quand on retire ce qui la porte.
  6. PEINTRE partagé : arcs d'un ``path`` échantillonnés, hachures d'un ``pattern``, dégradé de trait, ``dy`` ; le peintre
     du plancher reste un alias.
  7. Lot A : la provenance de f_u (S8) et l'hypothèse d'épaisseur (S3) dans l'annexe A2 ; les équivalents ELS (S1)
     calculés depuis la table dans le texte de la méthode (``methode.py``, l'onglet Méthode de l'écran Streamlit).

Lancement : python3 tests/test_soudures_note.py (depuis la racine).
"""
import base64
import contextlib
import copy
import html
import io
import json
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402
from reportlab.lib.pagesizes import A4, landscape  # noqa: E402
from reportlab.pdfgen import canvas as rl_canvas  # noqa: E402

from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import methode as ME  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import note_calcul as NC  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import routeur as R  # noqa: E402
from api_web import soudures as S  # noqa: E402
from api_web import soudures_carte as CA  # noqa: E402
from api_web import soudures_phrase as SP  # noqa: E402
from ndc_pdf import svg as SV  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def norm(s: str) -> str:
    return " ".join(s.replace("\u00a0", " ").replace("\u202f", " ").split())


def serre(s: str) -> str:
    """Sans aucun espace : les titres à lettres espacées (track) ressortent « L E  G R O U P E » de l'extraction."""
    return norm(s).replace(" ", "")


def pages(pdf: bytes):
    return [norm(p.get_text()) for p in pymupdf.open(stream=pdf, filetype="pdf")]


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def mod(e, chemin, valeur):
    m = S.modifier(e, chemin.split("/") if isinstance(chemin, str) else chemin, valeur)
    if m and not isinstance(m, C.Info):
        raise AssertionError(f"{chemin} = {valeur!r} refusé : {m}")
    return e


def cas_de(cfg, params=None, efforts=None, methode=None):
    c = ET.nouveau_cas(cfg)
    c["params"].update(params or {})
    c["efforts"].update(efforts or {})
    c["methode"].update(methode or {})
    return c


def seul(c):
    e = ET.nouvel_etat()
    e["cas"] = [c]
    return e


def note(e, infos=None):
    return NT.generer_note(e, ET.cas_actif(e), infos or {"nom_projet": "Hall B", "partie": "console", "indice": "A"})


def carte_taux(e) -> str:
    """Le taux de la CARTE de l'écran (``.sdr-taux``), tel qu'il s'affiche."""
    m = re.search(r'<span class="sdr-taux"[^>]*>([^<]+)</span>', S.resultat(copy.deepcopy(e))["resultat"])
    return norm(html.unescape(m.group(1))) if m else ""


ET_ = ET.nouvel_etat()

# les états : ceux de la recette de l'écran (les chemins de l'écran), les gabarits, leurs variantes
B = S.etat_bureau
ETATS = {cfg: seul(cas_de(cfg)) for cfg in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")}
ETATS.update({
    "C6 CHS par tronçons": seul(cas_de("C6", {"profil": "CHS 114.3x5", "troncons": {"n": 4, "l": 50}}, {"N": 60, "Vz": 15, "My": 4, "T": 1})),
    "C7 partielle": seul(cas_de("C7", {"penetration": "partielle", "p": 6})),
    "C8 cercle + segment": seul(cas_de("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": 60, "ang1": 0, "ang2": 360, "a": 4, "cote": 1,
                                                            "troncons": {"n": 3, "l": 50}},
                                                           {"type": "segment", "x1": -120, "y1": -80, "x2": 120, "y2": -80, "a": 5, "cote": 1}]},
                                       {"N": 20, "Vx": 10, "Vy": -30, "Mx": 2, "Mz": 1})),
    "C3 ELS": seul(cas_de("C3", None, {"V": 40}, {"mode": "els"})),
    "C5 HEA 200 six efforts": seul(cas_de("C5", {"profil": "HEA 200"}, {"N": -40, "Vz": 60, "Vy": 10, "My": -25, "Mz": 3, "T": 2})),
    "refus (gorge 2 mm)": seul(cas_de("C3", {"a": 2.0})),
    "C du bureau": B(),
    "1 passe": mod(B(), "passes", "continue"),
    "méthode simplifiée": mod(B(), "methode/ec", "simplifiee"),
    "règle du bureau": mod(B(), "methode/mode", "els"),
    "2 plats symétriques": mod(mod(B(), "deux_plats/mode", "symetrie"), "efforts/Vy", "-65"),
    "montant CHS": S.etat_montant(),
    "deux arcs opposés": mod(mod(mod(S.etat_montant(), "soudure", "arc"), "arcs/0/centre", "180"), "soudure", "deux"),
    "montant incliné 30°": mod(mod(S.etat_montant(), "pose", "incline"), "pose/angle", "30"),
})
ETATS["2 plats, N refusé"] = mod(copy.deepcopy(ETATS["2 plats symétriques"]), "efforts/N", "5")
ETATS["2 plats par plat"] = mod(mod(copy.deepcopy(ETATS["2 plats, N refusé"]), "deux_plats/mode", "par_plat"), "plats/0/N", "5")
e_ = B()
mod(e_, "prereglage", "perso")
ET.cas_actif(e_)["params"]["elements"].append(copy.deepcopy(ET.cas_actif(e_)["params"]["elements"][0]))
ETATS["doublon (Personnaliser, haut dupliqué)"] = S.normaliser(e_)
e_ = B()
mod(e_, "passes", "continue")
mod(e_, "prereglage", "perso")
S.modifier(e_, ["params", "elements", "1", "actif"], False)
ETATS["passe coupée (verticale décochée)"] = e_
e_ = S.nouvel_etat()
mod(e_, "prereglage", "c_gauche")
ETATS["sans charge"] = e_

# ================================================================
print("\n=== 1. Forme : la feuille et ses annexes, aucun débordement ===")
PDFS = {}
for nom, e in ETATS.items():
    t0 = time.time()
    pdf = note(e)
    dt = time.time() - t0
    PDFS[nom] = pdf
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    chk(f"{nom} : {doc.page_count} pages A4 paysage (la feuille, les annexes), taille normale sans débordement, {dt:.2f} s",
        doc.page_count >= 2 and all(abs(p.rect.width - 842) < 1 and abs(p.rect.height - 595) < 1 for p in doc)
        and NT.derniere_variante == "normale" and not NT.derniers_avertissements and dt < 2.0,
        f"{doc.page_count} p · {NT.derniere_variante} · {NT.derniers_avertissements} · {dt:.2f} s")
chk("un refus (gorge 2 mm) : la note sort quand même, « CALCUL IMPOSSIBLE » et le refus du moteur",
    "CALCUL IMPOSSIBLE" in pages(PDFS["refus (gorge 2 mm)"])[0] and "ne compte pas" in pages(PDFS["refus (gorge 2 mm)"])[0])


# ================================================================
print("\n=== 2. Le C du bureau : la phrase, le verdict, les nombres de la recette ===")
EB = ETATS["C du bureau"]
CB = ET.cas_actif(EB)
RB = ET.verifier(CB)


def ctl_c_du_bureau(pdf: bytes) -> dict:
    """Les garanties de la feuille du C du bureau, chacune nommée (la section 5 les mute)."""
    p1, p2 = pages(pdf)[:2]
    phrase = SP.texte(CB, RB, CB["nom"])
    nombres = ["A = Σ a·Leff = 10 × (130 + 180 + 130) = 4 400 mm²", "G = Σ a·Leff·P / A = (365,68 ; 0,00) mm",
               "Ix = 3 086,00 · Iy = 964,46 · Ixy = 0,00 cm⁴", "J = Ix + Iy = 3 086,00 + 964,46 = 4 050,46 cm⁴",
               "MG = MR + (R − G) × F", "R − G = (−365,68 ; 0,00) mm · F = (0,00 ; −32,50) kN",
               "Mz,G = Mz,R + ((R − G) × F)z = 0 + (−365,68 mm) × (−32,50 kN) = +11,885 kN·m", "bras = 365,68 mm",
               "q direct = a·F/A = 10 × (0 ; −32 500)/4 400 = (0,00 ; −73,86) N/mm",
               "q moment = a·Mz,G/J·(−Y ; X) = 10 × 11 884 659/40 504 621 × (−100,00 ; −95,68) = (−293,41 ; −280,74) N/mm",
               "q = q direct + q moment = (−293,41 ; −354,61) N/mm", "|q| = √(qx² + qy²) = √((−293,41)² + (−354,61)²) = 460,26 N/mm",
               "σ⊥ = (q·n)/a = +250,75/10 = +25,07 MPa", "τ⊥ = (q·t)/a = −250,75/10 = −25,07 MPa", "τ∥ = (q·e)/a = −293,41/10 = −29,34 MPa",
               "σc = √(σ⊥² + 3·(τ⊥² + τ∥²)) = √(25,07² + 3 × ((−25,07)² + (−29,34)²)) = 71,4 MPa",
               "lim c = fu/(βw·γM2) = 360/(0,8 × 1,25) = 360 MPa", "η⊥ = max(σ⊥ ; 0)/lim ⊥ = max(25,07 ; 0)/259,2 = 9,7 %",
               "η = max(ηc ; η⊥) = max(19,8 % ; 9,7 %) = 19,8 %", "simplifiée au même point : |q| = 460,26 ≤ Fw,Rd = 2 078,5 N/mm → 22,1 %"]
    titres = ["1CROQUIS·vudepuis+z", "2CORDONS", "3LEGROUPE", "4TRANSPORTENG", "5AUPOINTCRITIQUE", "6PROJECTIONSURLAGORGE(a=10mm)",
              "7VÉRIFICATIONEC3—directionnelle(§4.5.3.2)", "CONCLUSION"]
    return {
        "titre = la phrase (R2)": f"S1 — {phrase}" in p1,
        "pastille et conclusion : le même statut, le même taux": "CONFORME 19,8 %" in p1 and "Conforme · 19,8 % (EC3 directionnelle)" in p1,
        "référentiel figé, groupe entier": "NBN EN 1993-1-8:2005 + AC:2009, ANB · fu 360 MPa · βw 0,80 · γM2 1,25 · actions de calcul du groupe entier" in p1,
        "les blocs 1 à 7 et la conclusion, dans l'ordre": [serre(p1).find(t) for t in titres] == sorted(serre(p1).find(t) for t in titres)
                                                           and all(t in serre(p1) for t in titres),
        "les nombres de la recette, formules substituées": [n for n in nombres if n not in p1] == [],
        "tous les ex æquo : haut et bas": "haut et bas · bouts libres (270 ; ±100)" in p1,
        "le vrai signe moins": not re.search(r"(?<![\w)])-\d", p1 + p2),
        "le cordon et ses longueurs": "haut 150 130 10 1 19,8 %" in p1 and "verticale 200 180 10 2 10,7 %" in p1 and "Σ 500 440" in p1,
        "le croquis à l'échelle, ses cotes et ses textes": all(x in p1 for x in ("150", "200", "260", "Vy −32,5 kN", "bras 365,68", "Mz,G +11,885 kN·m",
                                                                              "G (365,68 ; 0,00)")) and "croquis à l'échelle 1:5" in p1,
        "A1 : les neuf points": p2.count("(0,00 ; −73,86)") == 9 and "(270,0 ; 100,0)" in p2 and "(335,0 ; −100,0)" in p2,
        "A2 : méthode, clauses, référentiel, sources": all(x in p2 for x in ("§4.5.3.2(6)", "§4.5.1", "§4.11", "NBN EN 1993-1-8:2005 + AC:2009", "Sources :")),
        "A3 : les quatre lectures, chacune à son point": all(x in p2 for x in ("EC3 directionnelle ◀ 19,8 %", "EC3 simplifiée 22,1 %",
                                                                            "Bureau k 100 (service) 46,9 %", "fvw,d/γF (indicatif) 33,2 %")),
    }


PB = PDFS["C du bureau"]
for k, v in ctl_c_du_bureau(PB).items():
    chk(f"C du bureau · {k}", v, [x for x in pages(PB)[0].split(" · ")][:3] if not v else "")

# ================================================================
print("\n=== 3. Les autres cas ===")
t = pages(PDFS["2 plats symétriques"])
chk("2 plats symétriques : ½ par plat, charge totale et par plat dans le bandeau ; le transport d'UN plat ; « par plat » au verdict",
    "½ par plat (symétrie établie) · charge totale Vy −65 kN · par plat Vy −32,5 kN" in t[0] and "4TRANSPORTENG(unplat)" in serre(t[0])
    and "Conforme · 19,8 % (EC3 directionnelle) · par plat" in t[0] and "½ chacun" in t[0] and "plat avant" in t[0], t[0][:300])
t = pages(PDFS["2 plats, N refusé"])
chk("2 plats, N +5 kN : À CORRIGER, le partage refusé et la proposition (les efforts de chaque plat), aucun taux",
    "À CORRIGER" in t[0] and "partage ½ refusé" in t[0] and "N = +5 kN : partage ✕" in t[0] and "donner les efforts de chaque plat" in t[0]
    and "Proposition :" not in t[0], t[0][:400])
t = pages(PDFS["2 plats par plat"])
chk("2 plats, efforts de chaque plat : « actions de calcul de chaque plat », le plat avant gouverne à 23,6 %",
    "actions de calcul de chaque plat" in t[0] and "plat avant gouverne" in t[0] and "23,6 %" in t[0], t[0][:300])
t = pages(PDFS["montant CHS"])
chk("montant CHS 88,9×4 : 15,6 %, ±X, My,G transporté depuis la hauteur, l'élévation cotée, les axes X, Y, Z",
    "CONFORME 15,6 %" in t[0] and "pourtour · ±X" in t[0] and "My,G = My,R + ((R − G) × F)y = 0 + (1 000,00 mm) × (1,00 kN) = +1,000 kN·m" in t[0]
    and "élévation" in t[0] and "z 1 000" in t[0] and "charges en axes X, Y, Z" in t[0] and "axe neutre" in t[0], t[0][:300])
t = pages(PDFS["règle du bureau"])
chk("méthode du bureau : efforts de service (bandeau, bloc 7), 46,9 %, ses hypothèses « à confirmer »",
    "efforts de service du groupe entier" in t[0] and "VÉRIFICATIONBUREAU—k100,g9,81(effortsdeservice)" in serre(t[0])
    and "Bureau k 100 (service)" in t[0] and "46,9 %" in t[0] and "à confirmer" in t[0], t[0][:300])
t = pages(PDFS["doublon (Personnaliser, haut dupliqué)"])
chk("doublon : À CORRIGER, la raison (150 mm en commun), les propositions calculées, « doublon » aux deux cordons — jamais « aucun cordon utile »",
    "À CORRIGER" in t[0] and "Deux cordons sur la même face : 150 mm en commun" in t[0] and "Propositions : garder haut seul" in t[0]
    and t[0].count("doublon") >= 3 and "aucun cordon utile" not in " ".join(t), t[0][:400])
t = pages(PDFS["C3"])
chk("quatre ex æquo (la console C3) : tous nommés", t[0].count("· ex æquo :") == 3, t[0].count("· ex æquo :"))
t = pages(PDFS["passe coupée (verticale décochée)"])
chk("une passe coupée en deux morceaux : chaque morceau nommé au croquis, la phrase du moteur à la conclusion",
    "passe haut · 1/2" in t[0] and "passe haut · 2/2" in t[0] and "Passe « haut » : 2 morceaux non contigus, soudés chacun d'un trait (§4.5.1)" in t[0], t[0][:300])
t = pages(PDFS["sans charge"])
chk("une note sans charge : CHARGE À POSER, le groupe (A, G, J) sans aucun taux", "CHARGE À POSER" in t[0] and "A = Σ a·Leff" in t[0]
    and "%" not in t[0].split("CORDONS")[1].split("3 LE")[0] if "CORDONS" in t[0] else False, t[0][:300])
with open(os.path.join(RACINE, "tests", "donnees", "soudures_v1", "gabarits.stab"), encoding="utf-8") as fh:
    v1 = S.normaliser(json.load(fh)["note"]["etat"])
t = pages(NT.generer_note(v1, v1["cas"][0], {}))
chk("une note v1 migrée : sa convention d'origine dite en annexe A2", "Note d'avant (version 1), recalculée selon la version 2 ; conventions d'origine :" in " ".join(t[1:]),
    [x for x in t[1].split(" ") if x][:20])

# ================================================================
print("\n=== 4. Le site : le bouton « Note PDF », le η de la carte, les autres cas ===")


def ctl_site(e) -> tuple:
    """(le taux de la carte, celui de la pastille du PDF que le routeur rend pour le bouton « Note PDF »)."""
    r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": copy.deepcopy(e), "quoi": "note_pdf",
                                         "infos": {"nom": "Soudures", "indice": "A"}})))
    p1 = pages(base64.b64decode(r["fichier"]["base64"]))[0]
    m = re.search(r"(?:NON CONFORME|CONFORME|À VÉRIFIER) (\S+ %)", p1)
    return carte_taux(e), (m.group(1) if m else None)


for nom in ("C du bureau", "2 plats symétriques", "montant CHS", "règle du bureau"):
    tc, tp = ctl_site(ETATS[nom])
    chk(f"{nom} : le PDF du bouton « Note PDF » porte le taux de la carte ({tc})", tc and tc == tp, (tc, tp))
deux = copy.deepcopy(ETATS["C du bureau"])
deux["cas"].append(copy.deepcopy(ET.cas_actif(ETATS["montant CHS"])))
deux["cas"][-1]["nom"] = "S2"
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": deux, "quoi": "note_pdf", "infos": {"nom": "Soudures"}})))
tt = pages(base64.b64decode(r["fichier"]["base64"]))
chk("une note de deux cas : quatre pages, l'annexe de chaque cas nomme l'AUTRE (A4, sa phrase, son verdict)",
    len(tt) == 4 and "A4" in tt[1] and "Tube CHS 88,9×4" in tt[1] and "CONFORME · 15,6 %" in tt[1] and "Plat sur âme" in tt[3], [len(tt), tt[1][-300:]])

# ================================================================
print("\n=== 5. Mutations : chaque garantie rougit ===")
with mutant(NC, "titre", lambda cas, res: "S1 — Soudure en C"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un titre qui n'est pas la phrase » : le contrôle R2 rougit", not g["titre = la phrase (R2)"])
vrai_statut = NC.statut
with mutant(NC, "statut", lambda cas, res: (lambda m, t, c: (m, f"{res['taux_max'] * 100:.0f} %" if t else t, c))(*vrai_statut(cas, res))):
    tc, tp = ctl_site(ETATS["C du bureau"])
chk("mutation « la note arrondit le taux à l'entier » : le contrôle « η du PDF = η de la carte » rougit", tc != tp, (tc, tp))
with mutant(CA, "texte_point", lambda cas, res: "haut, bout libre (270 ; 100)"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un seul point gouvernant nommé » : le contrôle des ex æquo rougit", not g["tous les ex æquo : haut et bas"])
with mutant(NC, "vecteur", lambda v, nd=2, z=None: "(" + " ; ".join(f"{x:.{nd}f}".replace(".", ",") for x in v[:2]) + ")"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un trait d'union pour le signe moins » : le contrôle du signe rougit", not g["le vrai signe moins"])
with mutant(NC, "actions", lambda cas, res: "actions de calcul"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « d'où viennent les efforts, tu » : le contrôle du groupe entier rougit", not g["référentiel figé, groupe entier"])
with mutant(NC, "cordons", lambda cas, res: ([], None)):
    t = pages(note(ETATS["doublon (Personnaliser, haut dupliqué)"]))
chk("mutation « les cordons d'un verdict interrompu, tus » : le contrôle du doublon rougit", t[0].count("doublon") < 3, t[0].count("doublon"))

# ================================================================
print("\n=== 6. Le peintre partagé ===")
pts = SV._chemin("M10,10 L20,10 A5,5 0 1 1 20,20 Z M0,0 L1,1")
chk("path : M L A Z puis un second sous-chemin ; l'arc est échantillonné (≥ 6 points), premier sous-chemin fermé",
    len(pts) == 2 and pts[0][1] is True and len(pts[0][0]) >= 8 and pts[1][1] is False)
cercle = SV._chemin("M50,0 A50,50 0 1 1 -50,0 A50,50 0 1 1 50,0 Z")[0][0]
chk("un cercle en deux arcs devient ≥ 24 points, tous à 50 ± 0,5 du centre",
    len(cercle) >= 24 and all(abs((x * x + y * y) ** 0.5 - 50) < 0.5 for x, y in cercle))
buf = io.BytesIO()
c = rl_canvas.Canvas(buf, pagesize=landscape(A4))
svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><pattern id="h" patternUnits="userSpaceOnUse" width="7" height="7" '
       'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" stroke="#6B7280" stroke-width="0.7"/></pattern>'
       '<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="90" x2="100" y2="90"><stop offset="0" stop-color="#2E7D46"/>'
       '<stop offset="1" stop-color="#9C3341"/></linearGradient></defs>'
       '<polygon points="10,10 60,10 60,40 10,40" fill="#E2E8F0"/><polygon points="10,10 60,10 60,40 10,40" fill="url(#h)"/>'
       '<path d="M70,10 L95,10 L95,40 L70,40 Z M78,18 L88,18 L88,32 L78,32 Z" fill="#F1F5F9" fill-rule="evenodd" stroke="#111"/>'
       '<line x1="0" y1="90" x2="100" y2="90" stroke="url(#g)" stroke-width="6"/>'
       '<text x="50" y="60" dy="10" font-size="8" text-anchor="middle">centre</text></svg>')
n0 = len(c._code)
SV.peindre_svg(c, svg, 20, 20, 300, 300)
code = "\n".join(c._code[n0:])
chk("hachures : des lignes sont tracées sous une découpe (W n … l … S), dégradé : 8 tronçons de couleurs distinctes, texte avec dy",
    code.count(" l") >= 20 and " W n" in code and code.count(" RG") >= 8 and "centre" in code)
from plancher.charges import peintre as PE  # noqa: E402
chk("le peintre du plancher est un alias du peintre partagé (Mat, transformation) avec ses motifs en aplats",
    PE.Mat is SV.Mat and PE.transformation is SV.transformation and "url(#chp_hc)" in PE.MOTIFS)

# ================================================================
print("\n=== 7. Lot A : provenance de f_u (S8), hypothèse d'épaisseur (S3), équivalents ELS (S1) ===")
import types  # noqa: E402

from acier import materiaux as MA  # noqa: E402
from acier.bibliotheques import DB, find  # noqa: E402
from acier.soudures import criteres as K  # noqa: E402


def attendus_els():
    """Le calcul, refait ici : f_vw,d/γ_F avec f_u de la table (3 ≤ t ≤ 100 mm, tableau 3.3 ANB) et β_w (tableau 4.1),
    la marge du bureau 1 − 98,1/τ (g = 9,81). S235 138,6 ; S275 148,5 ; S355 160,8 ; marges 29 % et 39 %."""
    tau = {n: K.k_equivalent_eurocode(MA.fu(n, 10.0), find(DB["aciers"], n)["bw"])["tau_N_mm2"] for n in ("S235", "S275", "S355")}
    fr = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    marge = {n: f"{(1 - K.tau_adm_bureau(K.K_BUREAU) / tau[n]) * 100:.0f} %" for n in tau}
    return [f"{fr(tau['S235'])} N/mm² pour le S235", f"{fr(tau['S275'])} pour le S275", f"{fr(tau['S355'])} pour le S355",
            f"plus sûre de {marge['S235']} ; sur du S355, de {marge['S355']}"]


def ctl_methode_els(me=ME) -> bool:
    """S1 : le texte de la méthode du bureau (``methode.SECTIONS``, l'onglet Méthode de l'écran Streamlit ; la note « à la main »
    du 07/12/2026 ne recopie plus ce texte — le test SUIT et lit sa source) imprime les équivalents Eurocode CALCULÉS depuis
    la table (148,5 et 160,8, marge 39 % en S355), jamais les anciens nombres du tableau 3.1 de l'EN (155,8 ; 174,5 ; 43 %)."""
    t = norm(" ".join(p for s_ in me.SECTIONS if s_["titre"].startswith("Méthode ELS") for p in s_["paragraphes"]))
    return all(a in t for a in attendus_els()) and "174,5" not in t and "155,8" not in t


def ctl_doc_etude() -> bool:
    """La copie de docs/acier/SOUDURES_ETUDE.md (un document ne lit pas le code : copie NOMMÉE, liée ici) dit les mêmes nombres."""
    with open(os.path.join(RACINE, "docs", "acier", "SOUDURES_ETUDE.md"), encoding="utf-8") as f:
        doc = norm(f.read())
    att = attendus_els()
    return (att[1] in doc and att[2] in doc and "174,5" not in doc and "155,8" not in doc
            and "plus sûre de 29 %** sur du S235" in doc and "39 % de marge" in doc)


def ctl_provenance_fu() -> bool:
    """S8 : la note dit d'où vient la f_u de référence (la pièce, son épaisseur, la bande, le tableau), comme l'écran — dans son
    annexe A2 ; S3 : sur un support « plat » sans épaisseur, l'hypothèse t_A = t est écrite."""
    t = " ".join(pages(NT.generer_note(ET_, cas_de("C3")))[1:])
    tp = " ".join(pages(NT.generer_note(ET_, cas_de("C3", {"poteau": "plat"})))[1:])
    return ("Acier de référence S235 (la pièce la plus faible) : fu = 360 N/mm² (pièce B, S235 de 10 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB)"
            in t and "plat support" not in t
            and "pièce A (plat support) : épaisseur non saisie, prise égale à t = 10 mm" in tp)


chk("S1 · le texte de la méthode du bureau : équivalents Eurocode calculés depuis la table (138,6 ; 148,5 ; 160,8 ; marges 29 % et 39 %)", ctl_methode_els())
chk("S1 · la copie de la doc d'étude (SOUDURES_ETUDE.md) dit les mêmes nombres (copie nommée, liée par ce contrôle)", ctl_doc_etude())
chk("S8, S3 · note, annexe A2 : provenance de f_u (pièce, épaisseur, bande, tableau 3.3 ANB) et hypothèse d'épaisseur du plat support", ctl_provenance_fu())


def oracle_els() -> bool:
    """L'oracle d'``attendus_els`` en ABSOLU (un contrôle séparé) : 148,5 en S275 et 160,8 en S355 (f_u du tableau 3.3 ANB)."""
    att = attendus_els()
    return att[1] == "148,5 pour le S275" and att[2] == "160,8 pour le S355"


def methode_mutee(avant: str, apres: str):
    """acier/soudures/methode.py rechargé depuis SA SOURCE après UN remplacement (mutation de SOURCE : le calcul des
    nombres du texte) ; « avant » doit y figurer une fois, sinon la mutation est périmée et la suite s'arrête."""
    with open(ME.__file__, encoding="utf-8") as f:
        src = f.read()
    if src.count(avant) != 1:
        raise AssertionError(f"mutation périmée : « {avant} » ({src.count(avant)} fois dans methode.py)")
    m = types.ModuleType("acier.soudures.methode")
    m.__package__, m.__file__ = "acier.soudures", ME.__file__
    exec(compile(src.replace(avant, apres), ME.__file__, "exec"), m.__dict__)
    return m


chk("S1 · l'oracle en absolu : 148,5 en S275, 160,8 en S355 (f_u du tableau 3.3 ANB)", oracle_els())
# (E4) une mutation de SOURCE : methode.equivalent reprend la f_u du tableau 3.1 de l'EN (le défaut d'avant) ; l'oracle n'est pas
# muté — c'est le CONTRÔLE du texte qui rougit (l'oracle reste vert)
rouge, oracle_vert = not ctl_methode_els(methode_mutee("MA.fu(nuance, T_FU)", '{"S235": 360.0, "S275": 430.0, "S355": 510.0}[nuance]')), oracle_els()
chk("mutation de source « methode.equivalent à la f_u du tableau 3.1 de l'EN » (155,8 et 174,5) : le contrôle de la méthode ELS rougit, "
    "l'oracle reste vert", rouge and oracle_vert and ctl_methode_els())
with mutant(NT.ET, "texte_fu", lambda ac: "—"):
    chk("mutation « provenance de f_u absente » : le contrôle de la note rougit", not ctl_provenance_fu())
with mutant(NT.ET, "texte_hypothese", lambda ac: None):
    chk("mutation « hypothèse d'épaisseur tue » : le contrôle de la note rougit", not ctl_provenance_fu())

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
