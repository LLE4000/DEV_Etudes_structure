# -*- coding: utf-8 -*-
"""La note de calcul « Soudures » au gabarit A3 des notes acier (``acier/soudures/note.py``, lot NA4 4/7 du 13/12/2026 — le
test SUIT la note A3 : avant, la note « à la main » du 07/12/2026, une feuille A4 et ses annexes par cas) et le peintre SVG
partagé ``ndc_pdf/svg.py``.

Chaque garantie rougit si on la retire (section 5 : les mutations) :
  1. FORME : la garde, puis la page de calcul du cas (deux au plus), A3 paysage, aucun débordement — les gabarits C1 … C8,
     leurs variantes, les cas de la recette de l'écran, un refus, un verdict interrompu, une note sans charge ; moins de 2 s.
  2. LE C DU BUREAU : le titre EST la phrase de l'écran (R2) ; le bandeau, le récapitulatif et la conclusion portent le même
     statut et le même taux ; le référentiel et « actions de calcul du groupe entier » ; les chapitres 1 à 9 ; les nombres de
     la recette, formules substituées (A, G, J, Mz,G, X, q,F, q,M, q, |q|, σ⊥, τ∥, σc, les limites, 19,8 %, 9,7 %) ; TOUS
     les ex æquo ; le vrai signe moins ; les autres lectures ; les dispositions ; les hypothèses.
  3. LES AUTRES CAS : deux plats (½ par plat, total et par plat ; le refus ; les efforts de chaque plat), le montant CHS
     (élévation, MY,G, ±X), la méthode du bureau, le doublon (sa raison et ses propositions, jamais « aucun cordon utile »),
     quatre ex æquo, la passe coupée en morceaux, une note sans charge, une note v1 (sa convention d'origine).
  4. LE SITE : la note du bouton « Note PDF » (le routeur) ; le η du PDF = le η de la carte ; la garde et ses cas.
  5. MUTATIONS : chaque garantie ci-dessus rougit quand on retire ce qui la porte.
  6. PEINTRE partagé : arcs d'un ``path`` échantillonnés, hachures d'un ``pattern``, dégradé de trait, ``dy`` ; le peintre
     du plancher reste un alias.
  7. Lot A : la provenance de f_u (S8) et l'hypothèse d'épaisseur (S3) dans les hypothèses de la note ; les équivalents ELS
     (S1) calculés depuis la table dans le texte de la méthode (``methode.py``, l'onglet Méthode de l'écran Streamlit).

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
print("\n=== 1. Forme : A3 paysage, la garde puis la page du cas, aucun débordement ===")
# (NA4 4/7, 13/12/2026 — le test SUIT la note au gabarit A3 des notes acier : la garde, puis une page de calcul par cas — deux
#  au plus —, sans page de plan ; avant, la note « à la main » du 07/12/2026 : une feuille A4 paysage et ses annexes)
PDFS, RENDUS = {}, {}
for nom, e in ETATS.items():
    t0 = time.process_time()
    pdf = note(e)
    dt = time.process_time() - t0
    PDFS[nom], RENDUS[nom] = pdf, NT.derniers_rendus[0]
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    n_calc = RENDUS[nom].note.pages
    chk(f"{nom} : {doc.page_count} pages A3 paysage (la garde, {n_calc} de calcul), sans débordement, {dt:.2f} s",
        doc.page_count == 1 + n_calc and 1 <= n_calc <= 2 and all(abs(p.rect.width - 1190.55) < 1 and abs(p.rect.height - 841.89) < 1 for p in doc)
        and not NT.derniers_avertissements and dt < 2.0, f"{doc.page_count} p · {NT.derniers_avertissements} · {dt:.2f} s")
chk("un refus (gorge 2 mm) : la note sort quand même, « CALCUL IMPOSSIBLE » et le refus du moteur",
    "CALCUL IMPOSSIBLE" in pages(PDFS["refus (gorge 2 mm)"])[1] and "ne compte pas" in pages(PDFS["refus (gorge 2 mm)"])[1])


# ================================================================
print("\n=== 2. Le C du bureau : la phrase, le verdict, les nombres de la recette ===")
EB = ETATS["C du bureau"]
CB = ET.cas_actif(EB)
RB = ET.verifier(CB)


def ctl_c_du_bureau(pdf: bytes) -> dict:
    """Les garanties de la page du C du bureau, chacune nommée (la section 5 les mute)."""
    p1 = pages(pdf)[1]
    phrase = SP.texte(CB, RB, CB["nom"])
    # (lot DH, étape 5, S3 point 10 — le harnais SUIT : « 4400 », « 3086 », « 4050 » avec leurs milliers à l'espace fine)
    nombres = ["A = Σ a·Leff = 10 × (130 + 180 + 130) = 4 400 mm²", "= 365,7 mm", "J = Ix + Iy = 3 086 + 964,5 = 4 050 cm⁴",
               "Mz,G = Mz,R + (xR − xG)·Fy − (yR − yG)·Fx = 0 + (−365,7 × (−32,5) − 0 × 0)/10³ = 11,88 kNm",
               "X = x − xG = 270 − 365,7 = −95,68 mm", "qy,F = a·Fy/A = 10 × (−32,5)/4 400 × 10³ = −73,86 N/mm",
               "qx,M = −a·Mz,G·Y/J = −10 × 11,88 × 100/4 050 × 10² = −293,4 N/mm", "qy = qy,F + qy,M = −73,86 − 280,7 = −354,6 N/mm",
               "|q| = √(qx² + qy²) = √((−293,4)² + (−354,6)²) = 460,3 N/mm", "σ⊥ = (qx·nx + qy·ny + qz·nz)/a = (−293,4 × 0 − 354,6 × (−0,7071) + 0 × 0,7071)/10 = 25,07 N/mm²",
               "τ∥ = (qx·ex + qy·ey + qz·ez)/a = (−293,4 × 1 − 354,6 × 0 + 0 × 0)/10 = −29,34 N/mm²",
               "n = (0 ; −0,7071 ; 0,7071) · t = (0 ; 0,7071 ; 0,7071) · e = (1 ; 0 ; 0)",
               "σc = √(σ⊥² + 3·(τ⊥² + τ∥²)) = √(25,07² + 3 × ((−25,07)² + (−29,34)²)) = 71,4 N/mm²",
               "fu/(βw·γM2) = 360/(0,80 × 1,25) 360,0", "0,9·fu/γM2 = 0,9 × 360/1,25 259,2",
               "η = σc/(fu/(βw·γM2)) = 71,4/360 = 19,8 %", "η = max(σ⊥ ; 0)/(0,9·fu/γM2) = 25,07/259,2 = 9,7 %"]
    titres = ["1Limites", "2Cordons", "3Groupedecordons", "4TransportenG", "5Forceparmmaupointquigouverne",
              "6Contraintesdansleplandegorge", "7Contraintedecomparaison", "8Vérifications", "9Contraintenormaleσ⊥"]
    # (02/01/2027 — la suite SUIT : « les données, puis les résolutions dans l'ordre » — la phrase de l'écran n'est plus le titre, chacun de
    #  ses mots est une donnée du tableau sous le dessin ; celle qui décide, puis le tableau de toutes, puis le détail des autres ; les
    #  lectures des autres méthodes restent à l'écran seul)
    return {
        "la phrase de l'écran, un mot par donnée (R2)": f"Soudure — S1 · {phrase.split(' · ')[0]}" in p1
                                                        and [m for m in phrase.split(" · ") if serre(m.replace("kN·m", "kNm")) not in serre(p1)] == [],
        "bandeau, tableau et conclusion : le même statut, le même taux": "CONFORME η max 19,8 %" in p1 and "CORDONS CONFORMES — EC3 directionnelle." in p1
                                                                       and "7Contraintedecomparaison71,4N/mm²≤360N/mm²19,8%OK" in serre(p1),
        "référentiel, groupe entier": "NBN EN 1993-1-8:2005 + AC:2009, ANB" in p1 and "actions de calcul du groupe entier" in p1,
        "les chapitres 1 à 9, dans l'ordre": [serre(p1).find(t) for t in titres] == sorted(serre(p1).find(t) for t in titres)
                                             and all(t in serre(p1) for t in titres),
        "les nombres de la recette, formules substituées": [n for n in nombres if n not in p1] == [],
        "tous les ex æquo : haut et bas": "Haut et bas · bouts libres (270 ; ±100)" in p1,
        "le vrai signe moins": not re.search(r"(?<![\w)])-\d", p1),
        "le cordon et ses longueurs": "haut 150 130 10 1 19,8 %" in p1 and "verticale 200 180 10 2 10,7 %" in p1 and "Σ 500 440" in p1,
        "le croquis, ses cotes et ses textes": all(x in p1 for x in ("150", "200", "260", "Vy −32,5 kN", "bras 365,68", "Mz,G +11,885 kNm",
                                                                    "G (365,68 ; 0,00)", "cotes en mm")),
        "les autres lectures restent à l'écran": not any(x in p1 for x in ("22,1 %", "46,9 %", "33,2 %", "en information")),
        "les dispositions et leurs références": "Gorges ≥ 3 mm (EN 1993-1-8 §4.5.2(2))" in p1,
        # (NA4 7/7, suit la relecture : les points « à confirmer » du référentiel sont du module — le plafond de σ⊥ est dit par
        # la ligne « où » de son chapitre, l'édition par le bandeau — ; la note n'en fait plus des hypothèses « À confirmer »)
        # (13/12/2026, suit la réponse du propriétaire : les hypothèses INDISPENSABLES — la portée, l'acier, le hors
        # domaine ; la répartition élastique est aux références et aux chapitres du groupe)
        "les hypothèses : la portée, l'acier, le hors domaine ; aucun « À confirmer » du module": all(
            x in p1 for x in ("Vérifié ici", "Acier de référence S235, la pièce la plus faible", "Hors domaine"))
            and "Répartition élastique du torseur" not in p1 and "À confirmer" not in p1 and "la traction seule" in p1,
    }


PB = PDFS["C du bureau"]
for k, v in ctl_c_du_bureau(PB).items():
    chk(f"C du bureau · {k}", v, pages(PB)[1][:300] if not v else "")

# ================================================================
print("\n=== 3. Les autres cas ===")
# (26/12/2026, réunion de l'étape 5 — la suite a TROUVÉ : l'écran écrit ses efforts avec leur indice depuis l'étape 5, et la note,
#  qui reprend la phrase de l'écran, imprimait « V<sub>y</sub> −65 kN » dans le bandeau des deux plats symétriques. Aucune des
#  notes de cette suite n'imprime une balise ni une entité)
_balises = {nom: sorted(set(re.findall(r"</?[a-zA-Z][a-zA-Z0-9]*>|&[a-z]+;|&#\d+;", " ".join(pages(pdf))))) for nom, pdf in PDFS.items()}
chk(f"aucune des {len(PDFS)} notes n'imprime une balise ni une entité de l'écran (« <sub> », « &lt; »…)",
    len(PDFS) >= 8 and not any(_balises.values()), {k: v for k, v in _balises.items() if v})
t = pages(PDFS["2 plats symétriques"])
chk("2 plats symétriques : ½ par plat, charge totale et par plat dans le bandeau ; « par plat » au verdict ; la coupe",
    "½ par plat (symétrie établie) · charge totale Vy −65 kN · par plat Vy −32,5 kN" in t[1]
    and "CORDONS CONFORMES — EC3 directionnelle · par plat." in t[1] and "½ chacun" in t[1] and "plat avant" in t[1], t[1][:300])
t = pages(PDFS["2 plats, N refusé"])
chk("2 plats, N +5 kN : À CORRIGER, le partage refusé et la proposition (les efforts de chaque plat), aucun taux pour verdict",
    "À CORRIGER" in t[1] and "partage ½ refusé" in t[1] and "partage ✕" in t[1] and "donner les efforts de chaque plat" in t[1]
    and "η max" not in t[1] and "Taux maximal" not in t[1], t[1][:400])
t = pages(PDFS["2 plats par plat"])
chk("2 plats, efforts de chaque plat : « actions de calcul de chaque plat », le plat avant gouverne à 23,6 %",
    "actions de calcul de chaque plat" in t[1] and "plat avant gouverne" in t[1] and "23,6 %" in t[1], t[1][:300])
t = pages(PDFS["montant CHS"])
chk("montant CHS 88,9×4 : 15,6 %, ±X, MY,G transporté depuis la hauteur, l'élévation cotée, les axes X, Y, Z",
    "CONFORME η max 15,6 %" in t[1] and "pourtour · ±X" in t[1]
    and "MY,G = MY,R + (zR − zG)·FX − (xR − xG)·FZ = 0 + (1 000 × 1 − 0 × 0)/10³ = 1 kNm" in t[1]
    and "ÉLÉVATION" in serre(t[1]) and "z 1 000" in t[1] and "CHARGESENAXESX,Y,Z" in serre(t[1]) and "axe neutre" in t[1], t[1][:300])
t = pages(PDFS["règle du bureau"])
chk("méthode du bureau : efforts de service (bandeau, vérification), 46,9 % (NA4 7/7 : sans les « À confirmer » du module)",
    "efforts de service du groupe entier" in t[1] and "Cequidécide·Gorge—règledubureau,effortsdeservice" in serre(t[1])
    and "Bureau k 100 (service)" in t[1] and "46,9 %" in t[1] and "À confirmer" not in t[1] and "Fadm = τadm·a" in t[1], t[1][:300])
t = pages(PDFS["doublon (Personnaliser, haut dupliqué)"])
chk("doublon : À CORRIGER, la raison (150 mm en commun), les propositions calculées, « doublon » aux deux cordons — jamais « aucun cordon utile »",
    "À CORRIGER" in t[1] and "Deux cordons sur la même face : 150 mm en commun" in t[1] and "Propositions : garder haut seul" in t[1]
    and t[1].count("doublon") >= 3 and "aucun cordon utile" not in " ".join(t), t[1][:400])
t = pages(PDFS["C3"])
chk("quatre ex æquo (la console C3) : tous nommés", t[1].count("· ex æquo :") == 3, t[1].count("· ex æquo :"))
t = pages(PDFS["passe coupée (verticale décochée)"])
chk("une passe coupée en deux morceaux : chaque morceau nommé au croquis, la phrase du moteur à la conclusion",
    "passe haut · 1/2" in t[1] and "passe haut · 2/2" in t[1] and "Passe « haut » : 2 morceaux non contigus, soudés chacun d'un trait (§4.5.1)" in t[1], t[1][:300])
t = pages(PDFS["sans charge"])
chk("une note sans charge : CHARGE À POSER, les cordons et leur groupe (A, G, J), aucun taux", "CHARGE À POSER" in t[1] and "A = Σ a·Leff" in t[1]
    and "J = Ix + Iy" in t[1] and "%" not in t[1], t[1][:300])
# (lot DH, étape 3, P7) la conclusion d'une note sans charge ne parle pas de taux : « CHARGE À POSER : aucun effort saisi. »
# (avant : « …, aucun taux. », lu dans la note SANS les taux) — avec et sans les taux
_conc_sc = [" ".join(pages(NT.generer_note(ETATS["sans charge"], None, {"sans_taux": x}))[1:]) for x in (False, True)]
chk("une note sans charge, avec et sans les taux : « CHARGE À POSER : aucun effort saisi. », sans le mot « taux » à la conclusion",
    all("CHARGE À POSER : aucun effort saisi." in x and "aucun taux" not in x for x in _conc_sc), [x[-300:] for x in _conc_sc])
with open(os.path.join(RACINE, "tests", "donnees", "soudures_v1", "gabarits.stab"), encoding="utf-8") as fh:
    v1 = S.normaliser(json.load(fh)["note"]["etat"])
t = pages(NT.generer_note(v1, v1["cas"][0], {}))
chk("une note v1 migrée : sa convention d'origine dite dans les hypothèses",
    "Note d'avant (version 1), recalculée selon la version 2 ; conventions d'origine :" in " ".join(t[1:]), t[1][:200])
# (lot DH, étape 3, P7 — défaut (1) du propriétaire : « dès 85 % » dans la note SANS les taux) la note v1, AVEC et SANS les
# taux, ne cite que les conventions de CALCUL de son cas (migration.NATURE) : aucune d'affichage (le statut lu sur le taux,
# son écriture, la clé « cordons »), toutes les autres
from acier.soudures import migration as MG_  # noqa: E402


def conventions_v1(etat_, sans_):
    txt = " ".join(pages(NT.generer_note(etat_, etat_["cas"][0], {"sans_taux": sans_}))[1:])
    conv = etat_["cas"][0]["origine"]["conventions"]
    affichees = [c for c in conv if MG_.NATURE.get(c) == "affichage" and c in txt]
    manquantes = [c for c in conv if MG_.NATURE.get(c) == "calcul" and c not in txt]
    return affichees, manquantes, len([c for c in conv if MG_.NATURE.get(c) == "affichage"])


for sans_ in (False, True):
    aff_, man_, n_aff_ = conventions_v1(v1, sans_)
    chk(f"note v1 {'SANS' if sans_ else 'AVEC'} les taux : aucune convention d'affichage ({n_aff_} dans le cas : « dès 85 % », « taux "
        "écrit à l'entier »), toutes les conventions de calcul", n_aff_ >= 2 and not aff_ and not man_ and "85 %" not in
        " ".join(pages(NT.generer_note(v1, v1["cas"][0], {"sans_taux": sans_}))[1:]), (aff_, man_))
with mutant(MG_, "NATURE", dict(MG_.NATURE, **{MG_.STATUT: "calcul"})):
    chk("mutation : STATUT classé « calcul » → « dès 85 % » revient dans la note v1, avec et sans les taux → rouge",
        all("dès 85 %" in " ".join(pages(NT.generer_note(v1, v1["cas"][0], {"sans_taux": x}))[1:]) for x in (False, True)))

# ================================================================
print("\n=== 4. Le site : le bouton « Note PDF », le η de la carte, les autres cas ===")


def ctl_site(e) -> tuple:
    """(le taux de la carte, celui du bandeau de la note que le routeur rend pour le bouton « Note PDF »)."""
    r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": copy.deepcopy(e), "quoi": "note_pdf",
                                         "infos": {"nom": "Soudures", "indice": "A"}})))
    p1 = pages(base64.b64decode(r["fichier"]["base64"]))[1]
    m = re.search(r"(?:NON CONFORME|CONFORME|À VÉRIFIER) η max (\S+ %)", p1)
    return carte_taux(e), (m.group(1) if m else None)


for nom in ("C du bureau", "2 plats symétriques", "montant CHS", "règle du bureau"):
    tc, tp = ctl_site(ETATS[nom])
    chk(f"{nom} : le PDF du bouton « Note PDF » porte le taux de la carte ({tc})", tc and tc == tp, (tc, tp))
deux = copy.deepcopy(ETATS["C du bureau"])
deux["cas"].append(copy.deepcopy(ET.cas_actif(ETATS["montant CHS"])))
deux["cas"][-1]["nom"] = "S2"
r = json.loads(R.traiter(json.dumps({"module": "soudures", "action": "telecharger", "etat": deux, "quoi": "note_pdf", "infos": {"nom": "Soudures"}})))
tt = pages(base64.b64decode(r["fichier"]["base64"]))
chk("une note de deux cas : la garde (son sommaire nomme le récapitulatif, puis chaque cas par sa phrase et sa page), le "
    "récapitulatif des soudures (13/12/2026 : à plusieurs cas ; chaque cas, son taux et son statut), puis la page de chaque cas",
    len(tt) == 4 and "S1 — Plat sur âme" in tt[0] and "S2 — Tube CHS 88,9×4" in tt[0] and "Récapitulatif des soudures" in tt[0]
    and "page 4" in tt[0] and "Récapitulatif des soudures" in tt[1] and all(x in tt[1] for x in ("19,8 %", "15,6 %", "CONFORME"))
    and "CONFORME η max 19,8 %" in tt[2] and "CONFORME η max 15,6 %" in tt[3], [len(tt), tt[0][-300:]])

# ================================================================
print("\n=== 5. Mutations : chaque garantie rougit ===")
from acier.soudures import note_a3_textes as TX_  # noqa: E402
from acier import substitution as SUB_  # noqa: E402
vraies_ = TX_.donnees
with mutant(TX_, "donnees", lambda cas, res: [x for x in vraies_(cas, res) if x[0] != "Cordons"]):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un mot de la phrase perdu » (les cordons) : le contrôle R2 rougit", not g["la phrase de l'écran, un mot par donnée (R2)"])
with mutant(TX_, "taux_texte", lambda t, nbsp=False: f"{t * 100:.0f} %"):
    tc, tp = ctl_site(ETATS["C du bureau"])
chk("mutation « la note arrondit le taux à l'entier » : le contrôle « η du PDF = η de la carte » rougit", tc != tp, (tc, tp))
with mutant(CA, "texte_point", lambda cas, res: "haut, bout libre (270 ; 100)"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un seul point gouvernant nommé » : le contrôle des ex æquo rougit", not g["tous les ex æquo : haut et bas"])
vrai_fmt = SUB_.fmt
with mutant(SUB_, "fmt", lambda v, nd=None: vrai_fmt(v, nd).replace("−", "-")):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « un trait d'union pour le signe moins » : le contrôle du signe rougit", not g["le vrai signe moins"])
with mutant(NC, "actions", lambda cas, res: "actions de calcul"):
    g = ctl_c_du_bureau(note(EB))
chk("mutation « d'où viennent les efforts, tu » : le contrôle du groupe entier rougit", not g["référentiel, groupe entier"])
with mutant(NC, "cordons", lambda cas, res: ([], None)):
    t = pages(note(ETATS["doublon (Personnaliser, haut dupliqué)"]))
chk("mutation « les cordons d'un verdict interrompu, tus » : le contrôle du doublon rougit", t[1].count("doublon") < 3, t[1].count("doublon"))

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
    """S8 : la note dit d'où vient la f_u de référence (la pièce, son épaisseur, la bande, le tableau), comme l'écran — dans ses
    hypothèses (NA4 4/7 : la note A3 ; avant, l'annexe A2 de la note « à la main ») ; S3 : sur un support « plat » sans
    épaisseur, l'hypothèse t_A = t est écrite."""
    t = " ".join(pages(NT.generer_note(ET_, cas_de("C3")))[1:])
    tp = " ".join(pages(NT.generer_note(ET_, cas_de("C3", {"poteau": "plat"})))[1:])
    return ("Acier de référence S235, la pièce la plus faible (pièce B, S235 de 10 mm : 3 ≤ t ≤ 100 mm, tableau 3.3 ANB)"
            in t and "plat support" not in t
            and "pièce A (plat support) : épaisseur non saisie, prise égale à t = 10 mm" in tp)


chk("S1 · le texte de la méthode du bureau : équivalents Eurocode calculés depuis la table (138,6 ; 148,5 ; 160,8 ; marges 29 % et 39 %)", ctl_methode_els())
chk("S1 · la copie de la doc d'étude (SOUDURES_ETUDE.md) dit les mêmes nombres (copie nommée, liée par ce contrôle)", ctl_doc_etude())
chk("S8, S3 · note, hypothèses : provenance de f_u (pièce, épaisseur, bande, tableau 3.3 ANB) et hypothèse d'épaisseur du plat support", ctl_provenance_fu())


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
