# -*- coding: utf-8 -*-
"""La PAGE A3 d'un garde-corps (acier/garde_corps/note.py, note_a3_textes.py, note_a3_vues.py), à la mesure et phrase par phrase :

  1. LA FORME, sur des états où chaque type, forme, fixation et méthode rencontre les autres TROIS PAR TROIS, et sur seize cas choisis : la
     couverture, puis une ou deux pages A3 ; rien ne déborde ; dans les dessins, aucun texte sous 6,9 pt, aucun qui en touche un autre, aucun
     hors de sa vue ; aucun indice écrit en toutes lettres (« q_h ») ; chaque chapitre finit par SON taux, celui du récapitulatif ;
  2. LES PHRASES des seize cas : bandeau, hypothèses, charges, chapitres dans l'ordre, récapitulatif, conclusion et réserves ;
  3. les limites de chaque pièce, à l'acier de SON épaisseur (S6) ; les documents du garde-corps, à la règle du moteur (E7).

La parité avec l'écran (taux, statuts, chaque ligne des fenêtres de calcul), la couverture, l'identification et les fichiers du
navigateur : tests/test_note_garde_corps.py.

(01/01/2027 — la suite SUIT le propriétaire : « passer la note en A3, le texte est trop petit », « retirer les explications de méthode ». Elle
remplace celle des deux pages A4 et de leur colonne de méthode, et la grille de 240 textes figés de cette note
(tests/test_note_garde_corps_grille.py) : ses 240 états ont été rendus une fois à la nouvelle mise en page — aucun débordement, 220 sur
une page, 20 sur deux —, la suite en garde de quoi couvrir chaque triplet de choix.)

Lancement : python3 tests/test_garde_corps_note.py (depuis la racine)."""
import itertools
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

import pymupdf  # noqa: E402

import note_cas_outils as O  # noqa: E402
from acier import etiquettes as ETQ  # noqa: E402
from acier import materiaux as MA  # noqa: E402
from acier.assemblages import schemas_peintre as PEINTRE  # noqa: E402
from acier.garde_corps import etat as ET  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402
from acier.garde_corps import note_a3_textes as TX  # noqa: E402
from acier.garde_corps import note_a3_vues as VU  # noqa: E402
from outils_notes import juge_dessins as JD  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + (f"  | {str(info)[:900]}" if info and not cond else ""))


def cas(nom="Garde-corps 1", type_="barreaudage", **kw):
    c = ET.nouveau_cas(nom, type_)
    for k, v in kw.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


INFOS = {"nom_projet": "Résidence des Tilleuls", "partie": "Balcons", "indice": "B", "date": "01/01/2027"}
serre = lambda t: re.sub(r"\s", "", O.norm(t))  # noqa: E731 — les phrases se comparent sans leurs blancs : une fin de ligne n'en est pas un
TRONCON = lambda L, s_max=1000, entraxes=(): {"L": L, "s_max": s_max, "entraxes": list(entraxes)}  # noqa: E731
BOULONS = {**FX.fixation_defaut()["ancrage"], "type": "boulon"}
CAS = {
    "défaut": cas(),
    "L lisses continue": cas("L", "lisses", geometrie={"forme": "L"}, montant={"section": {"nom": "RHS 60x40x3"}}, lisse={"appuis": "continue"}),
    "U plat boulons": cas("U", geometrie={"forme": "U", "fin": "mur", "troncons": [TRONCON(2100, 1200, (1200, 900)), TRONCON(1500), TRONCON(2000)]},
                          montant={"section": {"nom": "Plat 60x12"}}, fixation={"ancrage": BOULONS}),
    "murale": cas("mur", "murale"),
    "eurocode soudé C5": cas("EC", "panneau", methode={"mode": "eurocode"}, fixation={"type": "soudee"}, charges={"categorie": "C5"}),
    "scellé": cas("scellé", "main_courante", fixation={"type": "scellee"}),
    "cumul P": cas("P", charges={"mode": "P", "P": 1.2, "cumul": True}),
    "section libre": cas("libre", montant={"section": {"famille": "CAISSON", "dims": {"h": 60, "b": 40, "t": 3}}}),
    "latéral": cas("latéral", fixation={"type": "laterale"}),
    "latéral, soudure refusée": cas("p trop grande", fixation={"type": "laterale", "soudure": {"jonction": "partielle", "p": 4.0}}),
    "latéral L plat boulons": cas("latéral L", geometrie={"forme": "L"}, montant={"section": {"nom": "Plat 60x12"}}, fixation={
        "type": "laterale", "platine": {"bp": 200.0, "lp": 160.0, "tp": 10.0, "d_h": 60.0}, "ancrage": {**BOULONS, "ex": 140.0, "ey": 90.0}}),
    "U latéral eurocode": cas("U lat", geometrie={"forme": "U"}, fixation={"type": "laterale"}, methode={"mode": "eurocode"}),
    "U lisses latéral": cas("U lisses", "lisses", geometrie={"forme": "U"}, fixation={"type": "laterale"}),
    "U de 36 m": cas("U 36 m", geometrie={"forme": "U", "troncons": [TRONCON(12000) for _ in range(3)]}),
    "sans montant": cas("loggia", geometrie={"debut": "mur", "fin": "mur", "troncons": [TRONCON(2500, 3000)]}),
    "rampant industriel": cas("escalier", geometrie={"pente": 32.0}, charges={"categorie": "ind"}, methode={"fleche_mode": "mm", "fleche_val": 30.0}),
    "plat épais": cas("plat 20", montant={"section": {"nom": "Plat 80x20"}}),
}
AXES = {"type": ("barreaudage", "lisses", "panneau", "main_courante", "murale"), "forme": ("droite", "L", "U"), "cumul": (False, True),
        "fixation": ("platine", "laterale", "soudee", "scellee"), "methode": ("els", "eurocode")}


def triplets(choix):
    return set(itertools.combinations(enumerate(choix), 3))


def etats_de_la_grille():
    """Peu d'états, et chaque TRIPLET de choix au moins une fois : toujours celui qui en apporte le plus de nouveaux."""
    tous = list(itertools.product(*AXES.values()))
    reste, pris = set().union(*map(triplets, tous)), []
    while reste:
        pris.append(max(tous, key=lambda e: len(triplets(e) & reste)))
        reste -= triplets(pris[-1])
    return {" · ".join(map(str, (t, f, "cumul" if cu else "séparées", fx, m))): cas(
        "G", t, geometrie={"forme": f}, charges={"cumul": cu}, fixation={"type": fx}, methode={"mode": m}) for t, f, cu, fx, m in pris}


def rendre(c):
    """(le texte des pages du cas, sans la couverture ; les fautes de forme) de la note du cas ``c``."""
    vues, fautes, vrai = [], [], VU._Scenes.peindre

    def espion(self, d, s, x, y, w, h):
        vues.append((s.dessin, min((w - 2 * self.marge) / s.dessin.viewbox[2], (h - 2 * self.marge) / s.dessin.viewbox[3])))
        return vrai(self, d, s, x, y, w, h)
    with O.mutant(VU._Scenes, "peindre", espion):
        doc = pymupdf.open(stream=NT.generer_note({**ET.nouvel_etat(), "cas": [c]}, c, INFOS), filetype="pdf")
    r = NT.derniers_rendus[0]
    texte = " ".join(p.get_text() for p in list(doc)[1:])
    if len(doc) not in (2, 3) or any(abs(p.rect.width - 1190.6) > 1 or abs(p.rect.height - 841.9) > 1 for p in list(doc)[1:]):
        fautes.append(("pages", [tuple(map(round, p.rect.br)) for p in doc]))
    fautes += [("déborde", w) for w in NT.derniers_avertissements]
    fautes += [("indice en toutes lettres", x) for x in re.findall(r"[A-Za-zα-ω]_\S+", texte)[:3]]
    fautes += [("une unité de l'écran (les notes acier écrivent « kNm » et « N/mm² », dans les dessins aussi)", u) for u in ("kN·m", "MPa") if u in texte]
    petit = min(x["texte"] for x in r.note.dessins_poses)
    fautes += [("texte de dessin", petit)] if petit < JD.PLUS_PETIT["garde_corps"] else []
    for v, pt in vues:
        lg = PEINTRE.largeur_note(pt)
        fautes += [(v.aria[:40], x) for x in (ETQ.chevauchements(v, lg, pt) + ETQ.hors_de_la_vue(v, lg))[:2]]
    fautes += [("dernière ligne", b.titre, b.fin.resultat, b.taux) for g in r.page.groupes for b in g.blocs
               if b.ok is not None and serre(f"{b.fin.resultat} {b.fin.unite}").lstrip("=") != serre(b.taux)]
    # chaque message du moteur se lit dans la page (celui d'une travée de mur à mur, dans l'hypothèse de la hauteur et les réserves)
    dit = lambda m: serre(TX.ecrit(m).replace("À vérifier — ", "À vérifier : ").replace("kN·m", "kNm")).rstrip(".")  # noqa: E731
    fautes += [("message tu", m) for m in ET.verifier(c)["messages"] if not m.startswith("Sans montant") and dit(m) not in serre(texte)]
    if ET.verifier(c)["statut"] == ET.REFUS:            # (un calcul refusé : ses pièces calculées gardent leur taux, l'ouvrage n'en a pas)
        fautes += [("le taux d'un calcul refusé", m) for m in ("ηmax", "Tauxmaximal", "dimensionnant") if m in serre(texte)]
    return serre(texte), fautes, len(doc) - 1, petit


print("\n=== 1. La forme ===")
GRILLE = etats_de_la_grille()
RENDUS = {nom: rendre(c) for nom, c in {**GRILLE, **CAS}.items()}
mauvais = {nom: r[1] for nom, r in RENDUS.items() if r[1]}
une, deux = (sum(1 for r in RENDUS.values() if r[2] == n) for n in (1, 2))
chk(f"{len(GRILLE)} états (chaque triplet de types, formes, cumuls, fixations et méthodes) et {len(CAS)} cas choisis : {une} notes d'une page A3, "
    f"{deux} de deux ; rien ne déborde, les textes des dessins ne se touchent pas et ne sortent pas de leur vue (le plus petit : "
    f"{min(r[3] for r in RENDUS.values()):.2f} pt), chaque chapitre finit par son taux, chaque message du moteur est dit", not mauvais and len(GRILLE) >= 60 and une > 3 * deux,
    list(mauvais.items())[:5])

print("\n=== 2. Les phrases de la page ===")
RESERVE = "À vérifier : charge ponctuelle en tête non prise : 1 kN (0,5 kN en logement), NBN B 03-004."
CHEVILLES = "2 × 2 chevilles M12, trou de 14 mm (NRd 9 kN, VRd 12 kN), ex = 100 mm, ey = 100 mm."
REMPLISSAGE = " Qr (cas 3) charge le remplissage seul ; qr (cas 4), le remplissage, puis la main courante, les montants et leur fixation"
DIT = {
    "défaut": (
        # le bandeau et la conclusion
        "Garde-corps 1 — Barreaudage vertical · droit : 3,60 m en 4 travées de 0,90 m · 5 montants",
        "À VÉRIFIER η max 77,9 % — dimensionnant : Barreaux · Plat 30×8 · déversement · cas 3 · Qr seule", "Vérification à l'ELS",
        "GARDE-CORPS À VÉRIFIER — montants, main courante, barreaux, soudure, ancrages et platine sous 100 %, à l'ELS. Réserves : " + RESERVE,
        # les hypothèses, et ce que la note ne couvre pas
        "Hauteur : H = 1 100 mm au-dessus de la platine.",
        "Sections : montants RHS 50×30×3 ; main courante RHS 50×30×3 ; barreaux Plat 30×8 tous les 110 mm, à hbas = 100 mm ; lisse basse "
        "RHS 50×25×2,5 (froid), non calculée.", "Acier S235 : fy = 235 N/mm², fu = 360 N/mm², E = 210 000 N/mm².",
        "Fixation : platine 150 × 150 × 10 mm ; soudure cordon d'angle a = 4 mm ; " + CHEVILLES,
        "Masse indicative de l'acier : 99 kg ; la section la plus légère qui tient, comme montant principal : CHS 48,3×2,5 (2,82 kg/m, 91,4 %).",
        TX.NON_COUVERTS,
        # les limites et les charges
        "usage du bureau, en service : σadm = fy/1,5, τadm = σadm/√3, k = 100 kg/(mm·cm).",
        "1 Limites S235, à l'épaisseur de chaque pièce", "Montants · Main courante · Barreaux · Platine flexion, σeq σadm = fy/1,5 = 235/1,5 156,7 "
        "cisaillement τadm = σadm/√3 = 156,7/√3 90,5",
        "2 Charges efforts de service Chaque charge agit seule : un cas par charge ; le pire gouverne." + REMPLISSAGE + ".",
        "1 qh — charge linéaire horizontale sur la main courante 0,50 kN/m A · habitation — Tab. 6.12 EN 1991-1-1, valeur recommandée",
        "2 qv — charge linéaire verticale sur la main courante 0,50 kN/m usage du bureau",
        "3 Qr — charge ponctuelle horizontale sur le remplissage 0,50 kN NBN B 03-004 : Qk,h2",
        "4 qr — pression horizontale répartie sur le remplissage 0,50 kN/m² usage du bureau",
        # le montant, puis les montants un à un
        "3 Montant principal M2 · RHS 50×30×3 OK 63,7 % Cas 1 · qh seule (autres cas : cas 2 · qv seule 0,7 %, cas 4 · qr seule 30,6 %) ; "
        "H = 1 100 mm, strib = 900 mm, console encastrée en pied.", "M₁ = P₁·H = 0,45 × 1 100/10³ = 0,495 kNm",
        "ηf = f/fadm = 7,01/11 = 63,7 %", "M1 0,00 450 0,225 0,00 1 · qh 31,9 % OK M2 à M4 0,90 à 2,70 900 0,45 0,00 1 · qh 63,7 % OK",
        # la main courante, les barreaux (leur déversement)
        "L = 900 mm (l'entraxe le plus grand), sur deux appuis (une travée).", "EN 1993-1-1 §6.2, §6.3.2 OK 77,9 % dimensionnant",
        "L = 950 mm, eb = 110 mm, sur deux appuis ; Qr à mi-portée, ou qr × entraxe.", "ηLT = σ/(χLT·σadm) = 99/(0,811 × 156,7) = 77,9 %",
        # la fixation : la soudure a SA résistance, k·g/10
        "Cas 1 · qh seule ; en pied du montant M2 : N = 0,00 kN, V = 0,45 kN, M = 0,495 kNm (service). Point critique : θ = 270,0°.",
        "τadm = k·g/10 = 100 × 9,81/10 = 98,1 N/mm²", "η = |f|/Fadm = 232,5/392,4 = 59,3 %", "z = ex/2 + hp/2 = 100/2 + 50/2 = 75 mm",
        "ηt = Ft/Ft,Rd = 3,3/6 = 55,0 %", "ηailes = σailes/σadm = 57,2/156,7 = 36,5 %",
        # le récapitulatif : le sollicitant et le résistant du taux de chaque chapitre
        "3 Montant principal M2 · RHS 50×30×3 7,01 mm 11 mm 63,7 % OK", "6 Barreaux · Plat 30×8 99 N/mm² 127,1 N/mm² 77,9 % OK",
        "7 Soudure · cordon d'angle a = 4 mm 232,5 N/mm 392,4 N/mm 59,3 % OK",
        # les dessins
        "900 900 900 900 L = 3 600 H = 1 100", "RHS 50×30×3 · main courante", "ex = 100 bp = 150 ey = 100 lp = 150"),
    "L lisses continue": (
        "Lisses horizontales · en L : 3,60 m en 4 travées de 0,90 m ; 2,40 m en 3 travées de 0,80 m · 8 montants dont 1 d'angle",
        "2 lisses intermédiaires RHS 50×25×2,5 (froid) tous les 330 mm.", "strib = 900 mm (main courante continue : réaction kR·L = 1,223 × 900 mm)",
        "M5 · angle 3,60 850 0,20 + 0,225 0,00 1 · qh 38,7 % OK M6 à M7 4,40 à 5,20 960 0,48",
        "continue sur plusieurs appuis : 4 travées, les plus défavorables chargées, kM = 0,1206, kV = 0,6206 ; flèche comme sur deux appuis (montants souples).",
        "Mh = kM·qh·L² = 0,1206 × 0,5 × 900²/10⁶", "6 Lisses intermédiaires (2) · RHS 50×25×2,5 (froid)", "L₁ = 3 600"),
    "U plat boulons": (
        "en U : 2,10 m en travées de 1,20 m + 0,90 m ; 1,50 m en 2 travées de 0,75 m ; 2,00 m en 2 travées de 1,00 m · 6 montants dont 2 d'angle · fin "
        "ancrée dans le mur", "NON CONFORME η max 556,0 % — dimensionnant : Montant principal M5 · Plat 60×12 · flèche · cas 1 · qh seule",
        "strib,1 = 375 mm, strib,2 = 500 mm, console encastrée en pied ; à l'angle, vérifié dans les deux orientations.",
        "2 × 2 boulons M12 8.8, ex = 100 mm", "Soudure : bas : ne compte pas (gorge ≥ 3 mm et leff ≥ max(30 mm ; 6a) exigés ; a = 4, leff = 12 mm).",
        "EN 1993-1-8 Tab. 3.4", "GARDE-CORPS NON CONFORME — section, entraxe, hauteur ou ancrage à revoir.",
        "Ancrage de la main courante dans le mur (fin) : il reprend H = 0,25 kN et V = 0,25 kN (service) — à justifier avec le fabricant de la cheville."),
    "murale": (
        "Main courante murale sur consoles · droit : 3,60 m en 4 travées de 0,90 m · 5 consoles", "Hauteur : H = 1 100 mm au-dessus du sol.",
        "consoles Plat 50×10 à e = 100 mm du mur", "4 Console C2 · Plat 50×10", "e = 100 mm, strib = 900 mm, console encastrée dans le mur.",
        "Rv = qv·strib = 0,5 × 900/10³ = 0,45 kN", "M = Rv·e = 0,45 × 100/10³ = 0,045 kNm", "5 Consoles une à une",
        "à la platine de la console C2 : N = 0,00 kN, V = 0,45 kN", "Chaque charge agit seule : un cas par charge ; le pire gouverne. N° Charge",
        "main courante, consoles, soudure, ancrages et platine sous 100 %"),
    "eurocode soudé C5": (
        "Remplissage en panneau (verre, tôle)", "Eurocode (ELU)", "σlim = fy/γM0 = 235/1,00", "qh — charge linéaire horizontale sur la main courante 3,00 kN/m C5",
        "charges × γQ = 1,5, flèche sous charges de service.", "σ = γQ·M₁/Wel,y = 1,5 × 2,97 × 10⁶/5 425 = 821,2 N/mm²",
        "Hauteur : H = 1 100 mm au-dessus du plat existant.", "Montant soudé sur un plat existant : soudure cordon d'angle a = 4 mm.", "EN 1993-1-8 §4.5.3",
        "Remplissage en panneau (verre, tôle) : sa résistance sous Qr = 0,5 kN et qr = 0,5 kN/m² est à justifier par le fournisseur.",
        "Plat existant et ses ancrages à vérifier séparément : ils reçoivent au plus, par montant, N = 0,675 kN (compression), V = 4,05 kN"),
    "scellé": (
        "Main courante seule sur montants", "Hauteur : H = 1 100 mm au-dessus du scellement.", "Montant scellé, sa fixation n'est pas vérifiée.",
        "GARDE-CORPS À VÉRIFIER — montants et main courante sous 100 %", "la fixation n'est pas vérifiée (scellement à justifier séparément)."),
    "cumul P": (
        "qh et qv agissent ensemble (cas 1 + 2) ; le pire gouverne.", "1 P — charge ponctuelle horizontale en tête de chaque montant 1,20 kN saisie directe",
        "Cas 1 + 2 · qh et qv cumulées (autres cas", "σ = M₁/Wel,y + N/A", "dimensionnant : Ancrages · 2 × 2 chevilles M12 · interaction · cas 1 · qh seule",
        "Cas 1 + 2 · qh et qv cumulées ; en pied du montant M2 : N = 0,45 kN (compression)"),
    "section libre": ("montants Caisson 60×40×3", "3 Montant principal M2 · Caisson 60×40×3"),
    "latéral": (
        "au-dessus de la dalle ; les montants descendent de dh = 50 mm jusqu'au haut de la platine.", "platine latérale 150 × 150 × 10 mm (largeur × hauteur × épaisseur)",
        "H + dh = 1 100 + 50 = 1 150 mm", "M₁ = P₁·(H + dh) = 0,45 × (1 100 + 50)/10³", "N = 0,45 kN (arrachement P)", "z = ex = 100 mm",
        "4 chevilles M12 · vue de face", "Coupe horizontale sur la fixation"),
    # un calcul refusé : ni taux maximal ni pièce dimensionnante ; les pièces calculées gardent leur chapitre, la cause est dans la conclusion
    "latéral, soudure refusée": (
        "5 montants CALCUL IMPOSSIBLE Vérification à l'ELS", "soudure pénétration partielle p = 4 mm", "3 Montant principal M2 · RHS 50×30×3 OK 69,7 %",
        "8 Platine latérale 150 × 150 × 10 80,3 N/mm² 156,7 N/mm² 51,3 % OK CALCUL IMPOSSIBLE — Refus : soudure — soudures longitudinales : pénétration "
        "p = 4 mm plus grande que l'épaisseur t = 3 mm de la pièce"),
    "latéral L plat boulons": ("platine latérale 160 × 200 × 10 mm", "ex = 140 mm, ey = 90 mm.", "Soudure · cordon d'angle a = 4 mm"),
    "U latéral eurocode": ("VUE EN PLAN", "L₃ =", "à l'ELU selon l'Eurocode"),
    "U lisses latéral": ("VUE EN PLAN", "Lisses intermédiaires (2)"),
    "U de 36 m": ("37 montants dont 2 d'angle", "M13 · angle", "VUE EN PLAN"),
    "sans montant": (
        "sans montant, main courante de mur à mur · début ancré dans le mur, fin ancrée dans le mur", "aucun montant, la main courante porte de mur à mur.",
        "qr (cas 4), le remplissage, puis la main courante.", "L = 2 500 mm de mur à mur", "Fixation : la main courante est ancrée dans les murs.",
        "main courante et barreaux sous 100 %", "Lisse basse non calculée, elle porte de mur à mur.", "dans le mur (début) : il reprend H = 0,625 kN et V = 0,625 kN (service)"),
    "rampant industriel": (
        "rampant, pente 32° (entraxes mesurés suivant la pente)", "0,30 kN/m plateforme industrielle (machines) — EN ISO 14122-3", "fadm = 30 mm"),
    # (S6) chaque pièce à l'acier de SON épaisseur : 225 N/mm² au-delà de 16 mm, 235 en deçà
    "plat épais": ("Montants flexion, σeq σadm = fy/1,5 = 225/1,5 150,0", "Main courante · Barreaux flexion, σeq σadm = fy/1,5 = 235/1,5 156,7"),
}
# ce qu'une note ne doit plus dire : la méthode et la bibliothèque de l'ancienne ; ce qui n'existe pas dans ce garde-corps
NE_DIT_PAS = {**dict.fromkeys(CAS, ("DÉTAILS ET MÉTHODE", "Hors périmètre", "Modèle", "kN·m·", "SECTION ET BIBLIOTHÈQUE")),
              "murale": ("Qr (cas 3)", "Montant"), "scellé": ("Ancrages", "Platine", "Qr (cas 3)", "sur montants sur montants"),
              "eurocode soudé C5": ("σadm", "Ancrages · 2", "câble"), "sans montant": ("les montants et leur fixation", "Montant", "Ancrages ·"),
              "latéral": ("z = ex/2",), "U plat boulons": ("chevilles M12",)}


def manquent(nom, texte):
    return [x for x in DIT[nom] if serre(x) not in texte] + ["EN TROP : " + x for x in NE_DIT_PAS[nom] if serre(x) in texte]


absents = {nom: manquent(nom, RENDUS[nom][0]) for nom in CAS}
chk(f"les {sum(map(len, DIT.values()))} phrases attendues des {len(CAS)} cas sont écrites, celles d'une autre fixation, d'un autre type ou de l'ancienne "
    "note ne le sont pas", not any(absents.values()), {k: v for k, v in absents.items() if v})
TITRES = {"défaut": ("1Limites", "2Charges", "MONTANTS", "3Montantprincipal", "4Montantsunàun", "MAINCOURANTE", "5Maincourante", "REMPLISSAGE", "6Barreaux",
                     "FIXATION", "7Soudure", "8Ancrages", "9Platine", "10Récapitulatif"),
          "murale": ("1Limites", "2Charges", "MAINCOURANTE", "3Maincourante", "CONSOLES", "4ConsoleC2", "5Consolesuneàune", "FIXATION", "6Soudure",
                     "7Ancrages", "8Platine", "9Récapitulatif"),
          "sans montant": ("1Limites", "2Charges", "MAINCOURANTE", "3Maincourante", "REMPLISSAGE", "4Barreaux", "5Récapitulatif")}
desordre = {}
for nom, titres in TITRES.items():
    t, rangs = RENDUS[nom][0], []
    for x in titres:
        rangs.append(t.find(x, rangs[-1] + 1 if rangs else 0))
    if -1 in rangs:
        desordre[nom] = [x for x, r in zip(titres, rangs) if r < 0]
chk("les chapitres se suivent dans l'ordre de lecture, d'un garde-corps sur montants, d'une main courante murale et d'une loggia sans montant",
    not desordre, desordre)

print("\n=== 3. Les documents du garde-corps, à la règle du moteur (E7) ===")


def lire_doc(nom):
    with open(os.path.join("docs", "acier", nom), encoding="utf-8") as f_:
        return " ".join(f_.read().split())


def docs_justes(gc, etude):
    """GARDE_CORPS.md et GARDE_CORPS_ETUDE.md (des COPIES nommées : un document ne lit pas le moteur) : σ_adm = f_y/1,5, l'acier de la nuance ET
    de l'épaisseur de chaque pièce, aux valeurs de la table jusqu'à 16 mm."""
    s235, s355 = (f"{MA.fy(n, 16.0) / 1.5:.1f}".replace(".", ",") for n in ("S235", "S355"))
    return (gc.count(f"({s235} N/mm² pour le S235 jusqu'à 16 mm)") == 2 and gc.count("de l'épaisseur de chaque pièce") >= 2
            and f"({s235} N/mm² pour le S235)" not in gc and "3.4 ANB pour le S355 N/NL" in gc
            and f"({s235} N/mm² pour le S235, {s355} pour le S355, jusqu'à 16 mm" in etude and "f_y de l'épaisseur de chaque" in etude)


GC, ETUDE = lire_doc("GARDE_CORPS.md"), lire_doc("GARDE_CORPS_ETUDE.md")
chk("σ_adm = f_y/1,5 de la nuance et de l'épaisseur de chaque pièce : 156,7 et 236,7 N/mm² jusqu'à 16 mm", docs_justes(GC, ETUDE))

print("\n=== 4. Les contrôles voient ce qu'ils doivent voir ===")
developper, limites = TX.developper, TX.ME.limites
MUTATIONS = (
    ("les étiquettes d'un dessin ne se rangent plus", ETQ, "ranger", lambda v, *a, **k: v, "rampant industriel"),
    ("la note ne dit plus ce qu'elle ne couvre pas", TX, "NON_COUVERTS", "", "défaut"),
    ("la résistance de la soudure n'est plus justifiée", TX, "developper", lambda cle, ou, subs: developper(cle.replace("soudure", ""), ou, subs), "défaut"),
    ("toutes les pièces prennent la limite des plus minces", TX.ME, "limites", lambda m, fy: limites(m, 235.0), "plat épais"),
    ("la hauteur se mesure toujours de la platine", TX, "AU_DESSUS", {}, "scellé"),
    ("la masse garde une décimale que l'écran n'a pas", TX, "kilos", lambda x, nd=0: TX.EC.calculee(x, nd), "défaut"),
    ("un dessin garde les unités de l'écran", PEINTRE, "unites", lambda t: t, "latéral"))
survivantes = []
for nom, objet, attribut, valeur, etat in MUTATIONS:
    with O.mutant(objet, attribut, valeur):
        r = rendre(CAS[etat])
    if not r[1] and not manquent(etat, r[0]):
        survivantes.append(nom)
chk(f"{len(MUTATIONS)} erreurs volontaires dans la note, et les documents d'avant : toutes vues",
    not survivantes and not docs_justes(GC.replace(" jusqu'à 16 mm)", ")"), ETUDE), survivantes)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
