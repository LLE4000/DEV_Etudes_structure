# -*- coding: utf-8 -*-
"""LA RÈGLE DES COUPURES des notes (``ndc_pdf/coupures.py`` ; lot DH, étape 3, P5 : corrections K3.1 et K3.3, décisions
D1 à D9 du chef de lot du 17/12/2026) — sa TABLE de paires, sans corpus.

Défaut d'origine (le propriétaire, 15/12/2026) : « Mj,Rd = » en fin de ligne, « 241,3 kNm » sur la suivante. La garde
de classe (``tests/test_coupures_notes.py``) juge chaque coupure vue de tout le corpus des notes ; cette table juge la
RÈGLE elle-même, une paire à la fois — y compris les formes qu'aucune note du corpus n'écrit encore (« tableau » ⏎
« 6.1 », « annexe » ⏎ « B »…).

1. Chaque paire « a ⏎ b » (la fin d'une ligne, le début de la suivante) est jouée contre la RÈGLE (``coupures.motif``
   sur les mots de « a b », à l'espace entre les deux) ET contre le JUGE de la garde (``outils_notes.juge_coupures.juger``,
   écrit indépendamment, par la forme) : INTERDITES — la règle refuse, le juge voit une faute ; PERMISES — la règle
   permet, le juge ne voit rien. Les DÉSACCORDS VOULUS sont listés à part (``DESACCORDS``) : la règle est plus stricte que
   le juge (une liste fermée de désignations que le juge n'a pas, « 3 » ⏎ « à 5 » qu'il excuse par ses mots-outils), ou
   le repli de secours fait ce que le juge refuse (un groupe plus large que sa ligne) — un désaccord qui n'est pas dans
   la liste rougit, une entrée de la liste qui n'est plus un désaccord aussi.
2. La convention de chaque FONCTION de repli (D1, K3.3) : ``Doc.wrap`` (``FIN``) laisse × + − en fin de ligne,
   ``riche.envelopper`` (``TETE``) en tête de la suivante ; les substitutions de ``riche.formule_calee`` gardent leurs
   lignes de suite « = … » (D2).
3. Les REPLIS joués par le kit à la taille et à la largeur réelles des notes (les textes du plan : l'APRÈS de chaque
   défaut), le REPLI DE SECOURS (D5 : devant « = », puis la dernière espace ordinaire qui tient, puis une insécable ;
   jamais dans un mot), le texte riche (jamais entre deux jetons collés).
4. Mutations : la règle sans « nombre + mot », sans les désignations, sans « relation + valeur », sans les milliers,
   sans la convention de chaque fonction → la table rougit.
5. L'écart entre un nombre et le texte de la colonne suivante (``kit.ecart_col``) ne coupe jamais une ligne de plus.

    /usr/bin/python3.12 tests/test_coupures.py
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from ndc_pdf import coupures as CP  # noqa: E402
from ndc_pdf import kit as K  # noqa: E402
from ndc_pdf import mathx as MX  # noqa: E402
from ndc_pdf import riche as RI  # noqa: E402
from ndc_pdf.fonts import register_all, string_width  # noqa: E402
from outils_notes import juge_coupures as JC  # noqa: E402

register_all()
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:900]}]" if info and not cond else ""))


CONVENTION = {"wrap": CP.FIN, "tableau": CP.FIN, "bandeau": CP.FIN, "riche": CP.TETE}

# ------------------------------------------------------------------ 1. la table (le constat C18 de la vérification du
# plan, corrigé par D1 à D9 ; « a ⏎ b » : la fin d'une ligne, le début de la suivante)
INTERDITES = [
    ("wrap", "… (rangée 1, file 1) : Fz =", "25,00 kN, Fx = 0,00 kN", "après « = » devant une valeur"),
    ("wrap", "… en flexion : Mj,Rd =", "241,3 kNm < Mpl,Rd = 404,5 kNm", "après « = » devant une valeur"),
    ("wrap", "… wz = 1,31 · npl =", "0,4041 · Cyy = 1,003", "après « = » devant une valeur"),
    ("wrap", "… sous G + Q, x =", "3,00\u00a0m", "après « = » devant une valeur"),       # (l'unité liée par une insécable)
    ("wrap", "… soudure Fz=", "25,00 kN", "après « = » devant une valeur"),
    ("wrap", "… aLT = 0,9895 · Cyy", "= 1,003", "avant « = »"),
    ("riche", "… de la soudure à l'ELS (k", "= 100 kg/(mm·cm)) ; la note", "avant « = »"),
    ("riche", "… my min = -41,9", "kN·m/m (3.a · k = 2)", "entre un nombre et son mot"),
    ("riche", "… de la soudure k = 100", "kg/(mm·cm)", "entre un nombre et son mot"),
    ("wrap", "… le module de réaction 0,25", "N/mm³ du sol", "entre un nombre et son mot"),
    ("wrap", "… la poutre : 73,2", "cm", "entre un nombre et son mot"),
    ("wrap", "… découpé en 3", "tronçons de 37,5 mm", "entre un nombre et son mot"),
    ("riche", "… EN 338:2016 ; EN", "14080:2013", "entre une désignation et son numéro"),
    ("wrap", "… vérifiés selon EN", "1993-1-8 § 4.5", "entre une désignation et son numéro"),
    ("riche", "… le plus léger qui tient : CHS", "48.3x2.5 (η 91 %)", "entre une désignation et son numéro"),
    ("wrap", "… de la figure C.1 de l'EN", "1168 pour chaque type de hourdis", "entre une désignation et son numéro"),
    ("wrap", "… de la figure C.1 de l’EN", "1168", "entre une désignation et son numéro"),
    ("wrap", "… selon la NBN", "B 51-001 (méthode ELS)", "entre une désignation et son numéro"),
    ("wrap", "… (celui du poteau : §", "29) ; la note", "entre une désignation et son numéro"),
    ("wrap", "… la cornière L", "120x120x15 en S355", "entre une désignation et son numéro"),
    ("wrap", "… boulons M20", "8.8 en simple cisaillement", "entre une désignation et son numéro"),
    ("wrap", "… voir le tableau", "6.1 de l'EN", "entre une désignation et son numéro"),
    ("wrap", "… voir le Tableau", "6.1", "entre une désignation et son numéro"),
    ("wrap", "… valeurs du Tab.", "3.4 de la norme", "entre une désignation et son numéro"),
    ("wrap", "… boulons de classe", "8.8 et rondelles", "entre une désignation et son numéro"),
    ("wrap", "… comme le montre la fig.", "2 ci-dessous", "entre une désignation et son numéro"),
    ("wrap", "… comme le montre la figure", "C.1 de l'annexe", "entre une désignation et son numéro"),
    ("wrap", "… la méthode de l'annexe", "B de l'EN 1992-4", "entre une désignation et son numéro"),
    ("wrap", "… selon l'art.", "5 du règlement", "entre une désignation et son numéro"),
    ("wrap", "… selon l'Eurocode", "3 partie 1-8", "entre une désignation et son numéro"),
    ("wrap", "… la pièce n°", "12 du plan", "entre une désignation et son numéro"),
    ("wrap", "… le diamètre Ø", "16 mm", "entre une désignation et son numéro"),
    ("wrap", "… vérifiés selon l'EN 1993-", "1-8 § 4.5", "dans le trait d'union d'une référence"),
    ("riche", "… dalle D1, «", "Constant symmetric ». Les", "après une ouvrante"),
    ("riche", "… dalle D1, « Constant", "symmetric ». Les", None),
    ("riche", "… dalle D1, « Constant symmetric", "». Les charges", "avant une ponctuation haute ou une fermante"),
    ("wrap", "… max(1,4 × 60/22 − 1,7", "; 2,5) = 2,12", "avant une ponctuation haute ou une fermante"),
    ("wrap", "… l'état du classeur", ": OK.", "avant une ponctuation haute ou une fermante"),
    ("riche", "… la distance b ≥", "25 cm entre les", "après une relation (elle ouvre la ligne suivante)"),
    ("riche", "… les brins 130 ≤", "255 mm", "après une relation (elle ouvre la ligne suivante)"),
    ("wrap", "… c = 225 mm <", "1,5·hef = 450 mm (et ≤ 0,5·hef = 150 mm)", "après une relation (elle ouvre la ligne suivante)"),
    ("wrap", "… = 44 MNm/rad →", "pied SEMI-RIGIDE", "après une relation (elle ouvre la ligne suivante)"),
    ("riche", "… les plots 140,0 = 2", "560,0 kN", "dans les milliers d'un nombre"),
    ("riche", "… soit 1", "234,5 kN au total", "dans les milliers d'un nombre"),
    ("wrap", "… wz = 1,31", "· npl = 0,4041", "avant « · » séparateur"),
    ("wrap", "… M_Ed = −", "1,50 kNm", "entre un signe et son nombre"),
    ("wrap", "… N/6 + 10", "× 130 × (2 × 34,32 + 10)", "avant × + − (le signe finit la ligne)"),
    ("tableau", "R·(e/2", "− uV)", "avant × + − (le signe finit la ligne)"),
    ("riche", "… min(em ; 0,9·L) +", "2·h (tableau 6.1)", "après × + − (le signe ouvre la ligne suivante)"),
    ("riche", "… M = 12,0 ×", "0,9", "après × + − (le signe ouvre la ligne suivante)"),
    # (constat de relecture du 18/12/2026) une valeur écrite par son CALCUL — des nombres et des opérateurs, sans aucun
    # symbole — est une valeur : la note sans les taux écrit un rapport repris par son quotient (K2.5) ; un vecteur aussi
    ("wrap", "… wy = 1,144 · npl =", "108/(5382/1) · aLT = 0,9982", "après « = » devant une valeur"),
    ("wrap", "η = Fw,Ed / Fw,Rd =", "(3,2 + 1,1)/9,8", "après « = » devant une valeur"),
    ("wrap", "… t = (0,0203 ; 0,7068 ; 0,7071) · e =", "(−0,9996 ; 0,0287 ; 0)", "après « = » devant une valeur"),
    ("wrap", "… = 2 × 450 =", "0,9 × 360/1,25 · la suite", "après « = » devant une valeur"),
    # (lot DH, étape 4, P8 — R11, reliquat 47) une CHAÎNE d'égalités qui finit par une valeur se tient comme une valeur :
    # la note des soudures coupait « … · My,R = » ⏎ « Mz = 0 kNm · Mz,R = T = 0 kNm »
    ("wrap", "… · Mz,G = 0 kNm · My,R =", "Mz = 0 kNm · Mz,R = T = 0 kNm", CP.MOTIF_CHAINE),
    ("wrap", "… · Mz,R =", "T = Mz = 0 kNm", CP.MOTIF_CHAINE),
    ("riche", "… · My,R =", "Mz = 0 kNm", CP.MOTIF_CHAINE),
]
PERMISES = [
    # (R11) la chaîne se coupe AVANT son premier membre ; une FORMULE après « = » n'est pas un symbole
    ("wrap", "… · Mz,G = 0 kNm ·", "My,R = Mz = 0 kNm"),
    ("wrap", "… Σ =", "Fv,Ed/Fv,Rd = 0,56 ≤ 1"),
    ("wrap", "… (rangée 1, file 1) :", "Fz = 25,00 kN, Fx = 0,00 kN"),
    ("wrap", "… en flexion :", "Mj,Rd = 241,3 kNm < Mpl,Rd = 404,5 kNm"),
    ("wrap", "… wz = 1,31 ·", "npl = 0,4041 · Cyy = 1,003"),
    ("wrap", "… de raideur k =", "3·E·I·L/(a²·(L − a)²) à l'abscisse de la filière"),   # une FORMULE (des symboles)
    ("wrap", "M =", "2 × fy × W"),
    ("wrap", "L = 6,00 m pour", "la travée"),
    ("wrap", "… c = 225 mm", "< 1,5·hef = 450 mm"),
    ("wrap", "… vérifiés selon", "EN 1993-1-8 § 4.5"),
    ("wrap", "… minimale de la poutre :", "73,2 cm"),
    ("wrap", "… < section d'armature", "requise : 1961 mm²"),
    ("wrap", "… (celui du poteau :", "§ 29) ; la note"),
    ("wrap", "… N/6 + 10 ×", "130 × (2 × 34,32 + 10)"),
    ("tableau", "R·(e/2 −", "uV)"),
    ("riche", "… min(em ; 0,9·L)", "+ 2·h (tableau 6.1)"),
    ("riche", "… de la soudure à l'ELS", "(k = 100 kg/(mm·cm)) ; la note"),
    ("wrap", "… espacés de (n1 −", "1)·p1 = 140 mm"),                      # D4 : dans une courte parenthèse
    ("wrap", "… le moment fléchissant,", "puis l'effort tranchant"),
    ("wrap", "… les combinaisons ;", "la note les reprend"),
    ("riche", "… ELU · G", "+ Q"),                                        # (riche : le signe ouvre la ligne suivante)
]
# les DÉSACCORDS VOULUS (paire → ce que dit le juge) : la règle est plus stricte que le juge — la liste fermée des mots
# qui désignent un numéro (le juge n'a pas de liste faite à la main), le signe seul devant son nombre, « · » séparateur
# (D4) : le juge n'y voit pas de faute, la règle n'y coupe pas. (Le juge du 18/12/2026 a appris « (k » ⏎ « = 100 … »,
# les milliers, la relation en fin de ligne quoi qui suive et la valeur dont l'unité est liée par une insécable : ces
# paires ne sont plus des désaccords.)
DESACCORDS = {
    ("wrap", "… voir le tableau", "6.1 de l'EN"): "« tableau » : la liste fermée des désignations de la règle",
    ("wrap", "… voir le Tableau", "6.1"): "« Tableau » : la liste fermée des désignations de la règle",
    ("wrap", "… valeurs du Tab.", "3.4 de la norme"): "« Tab. » : la liste fermée des désignations de la règle",
    ("wrap", "… boulons de classe", "8.8 et rondelles"): "« classe » : la liste fermée des désignations de la règle",
    ("wrap", "… comme le montre la fig.", "2 ci-dessous"): "« fig. » : la liste fermée des désignations de la règle",
    ("wrap", "… comme le montre la figure", "C.1 de l'annexe"): "« figure » : la liste fermée des désignations de la règle",
    ("wrap", "… la méthode de l'annexe", "B de l'EN 1992-4"): "« annexe » : la liste fermée des désignations de la règle",
    ("wrap", "… selon l'art.", "5 du règlement"): "« art. » : la liste fermée des désignations de la règle",
    ("wrap", "… selon l'Eurocode", "3 partie 1-8"): "« Eurocode » : la liste fermée des désignations de la règle",
    ("wrap", "… M_Ed = −", "1,50 kNm"): "le juge ne voit pas un signe seul devant son nombre",
    ("wrap", "… wz = 1,31", "· npl = 0,4041"): "« · » séparateur : D4, la règle seule",
    # (lot DH, étape 4, P8 — R11) le juge de la garde lit « = » devant un symbole comme une formule (une coupure permise) :
    # la chaîne d'égalités est la règle seule ; la mutation « sans la chaîne » la garde
    ("wrap", "… · Mz,G = 0 kNm · My,R =", "Mz = 0 kNm · Mz,R = T = 0 kNm"): "R11 : la chaîne d'égalités, la règle seule",
    ("wrap", "… · Mz,R =", "T = Mz = 0 kNm"): "R11 : la chaîne d'égalités, la règle seule",
    ("riche", "… · My,R =", "Mz = 0 kNm"): "R11 : la chaîne d'égalités, la règle seule",
}


def mots_de(a, b):
    """Les mots de « a b » tels que la règle les lit (``Doc.wrap`` : séparés par l'espace ordinaire) et le rang de l'espace
    entre a et b."""
    ma = [m for m in a.split(" ") if m]
    return ma + [m for m in b.split(" ") if m], len(ma) - 1


def regle(sorte, a, b):
    mots, i = mots_de(a, b)
    return CP.motif(mots, i, CONVENTION[sorte])


def jouer_table():
    """[(paire, attendu, ce que dit la règle, ce que dit le juge)] — attendu : le motif de la règle (INTERDITES ; None :
    la règle permet, mais elle est là pour montrer que la coupure voisine est permise) ou « permise »."""
    out = []
    for sorte, a, b, att in INTERDITES:
        out.append(((sorte, a, b), att, regle(sorte, a, b), JC.juger(sorte, a, b)))
    for sorte, a, b in PERMISES:
        out.append(((sorte, a, b), "permise", regle(sorte, a, b), JC.juger(sorte, a, b)))
    return out


def ecarts(table):
    """(fautes de la règle, désaccords juge/règle hors de la liste, entrées de la liste qui ne sont plus des désaccords)."""
    fautes, hors, perimes = [], [], []
    for paire, att, vu, juge in table:
        if att == "permise":
            if vu is not None:
                fautes.append((paire, "la règle refuse : " + vu))
        elif vu != att:
            fautes.append((paire, f"la règle dit {vu!r}, attendu {att!r}"))
        interdite = vu is not None
        desaccord = interdite != bool(juge)
        if desaccord and paire not in DESACCORDS:
            hors.append((paire, vu, juge))
        if not desaccord and paire in DESACCORDS:
            perimes.append(paire)
    return fautes, hors, perimes


TABLE = jouer_table()
f_, h_, p_ = ecarts(TABLE)
chk(f"la table : {len(INTERDITES)} paires interdites et {len(PERMISES)} permises, chacune jugée par la règle comme attendu",
    not f_, f_[:6])
chk(f"… et par le juge de la garde, aux {len(DESACCORDS)} désaccords voulus près (la règle plus stricte que le juge)",
    not h_, h_[:6])
chk("… chaque désaccord de la liste en est encore un (une entrée périmée rougit)", not p_, p_[:6])
for paire, raison in DESACCORDS.items():
    print(f"        désaccord voulu : « {paire[1]} ⏎ {paire[2]} » ({paire[0]}) — {raison}")

# ------------------------------------------------------------------ 2. la convention de chaque fonction (D1, K3.3)
conv = [(regle("wrap", "… N/6 + 10", "× 130"), regle("wrap", "… N/6 + 10 ×", "130")),
        (regle("riche", "… N/6 + 10", "× 130"), regle("riche", "… N/6 + 10 ×", "130"))]
chk("la convention de chaque fonction : Doc.wrap ne coupe jamais AVANT × + − (le signe finit la ligne), riche.envelopper "
    "jamais APRÈS (il ouvre la suivante)", conv[0][0] is not None and conv[0][1] is None and conv[1][0] is None
    and conv[1][1] is not None, conv)
# D2 : les substitutions de formule_calee gardent leurs lignes de suite « = … » (la méthode « tête » des notes béton et
# bois) — le juge les accepte
MS = MX.MathStyle(ink=K.hx("#000000"))
suite = RI.lignes_suite(["y_G", r"Σ A_i y_i / Σ A_i", r"(−15,1581 · 12 + 3,2 · 40,5 + 7,77 · 18)/(12 + 40,5 + 18)"],
                        r"\res{1,7 mm}", MS, 7.6, 160.0)
chk(f"D2 : une substitution repliée garde ses lignes de suite « = … » ({len(suite)} lignes) et le juge les accepte",
    len(suite) >= 2 and all(ln.startswith("= ") for ln in suite[1:])
    and not any(JC.juger("formule", a, b) for a, b in zip(suite, suite[1:])), suite)

# ------------------------------------------------------------------ 3. les replis du kit, à la taille et à la largeur
# réelles (l'APRÈS de chaque défaut du plan ; polices des notes)
DOC = K.Doc.__new__(K.Doc)


def wrap(s, f, t, w):
    return DOC.wrap(s, f, t, w)


REPLIS = [
    # (texte, police, taille, largeur, une ligne qui doit être lue telle quelle, une ligne qui ne doit pas l'être)
    ("Résistance du joint en flexion : Mj,Rd = 241,3 kNm < Mpl,Rd = 404,5 kNm — joint à résistance partielle (§5.2.3).",
     "Carlito", 7.6, 140.0, "Mj,Rd = 241,3 kNm", "Mj,Rd ="),
    ("Doubles cornières sur poteau, rangée la plus sollicitée (rangée 1, file 1) : Fz = 25,00 kN, Fx = 0,00 kN",
     "Carlito", 7.6, 240.0, "Fz = 25,00 kN, Fx = 0,00 kN", "Fz ="),
    ("Distance au bord (EC2-4 §7.2.1.7-8) : c = 225 mm < 1,5·hef = 450 mm (et ≤ 0,5·hef = 150 mm)",
     "Carlito", 7.6, 200.0, "< 1,5·hef = 450 mm (et ≤ 0,5·hef = 150 mm)", "<"),
    ("Hauteur de la poutre : 40 cm < hauteur minimale de la poutre : 73,2 cm", "Heros", 7.2, 209.9,
     "73,2 cm", "73,2"),
]
for txt, f, t, w, doit, jamais in REPLIS:
    ls = wrap(txt, f, t, w)
    chk(f"Doc.wrap à {w:.0f} pt : « {doit} » est lu d'un tenant, aucune ligne ne finit sur « {jamais} »",
        any(doit in ln for ln in ls) and not any(ln.endswith(jamais) for ln in ls[:-1])
        and all(string_width(ln, f, t) <= w + 0.01 for ln in ls), ls)
# le repli de secours (D5) : « Padm = 934,8 kN » dans une case où seul « = 934,8 kN » tient — devant « = »
ls = wrap("Padm = 934,8 kN", "Carlito", 8.0, string_width("= 934,8 kN", "Carlito", 8.0) + 1)
chk(f"repli de secours : un groupe plus large que sa ligne se coupe devant « = » ({' ⏎ '.join(ls)})",
    ls == ["Padm", "= 934,8 kN"], ls)
DESACCORD_SECOURS = JC.juger("wrap", *ls)
chk("… ce que le juge de la garde refuse (le prix d'un groupe plus large que sa ligne : aucune note du corpus ne le "
    f"paie) : {DESACCORD_SECOURS}", bool(DESACCORD_SECOURS), DESACCORD_SECOURS)
# puis la dernière espace ordinaire qui tient (le groupe « η = 0,85 pour » : « = 0,85 pour » ne tient pas non plus) ;
# le remplissage reprend ensuite ses morceaux (« η » et « = 0,85 » tiennent ensemble)
W_ = string_width("= 0,85 pour", "Carlito", 8.0) - 1
ls = wrap("η = 0,85 pour la travée", "Carlito", 8.0, W_)
chk(f"repli de secours : ensuite la dernière espace ordinaire qui tient ({' ⏎ '.join(ls)})",
    ls == ["η = 0,85", "pour la", "travée"] and all(string_width(x, "Carlito", 8.0) <= W_ for x in ls), ls)
# puis une insécable, en dernier recours — là où la règle couperait (après le signe, convention FIN)
NB = "\u00a0"
COMB = NB.join(["G", "+"] + [x for c in "BCDEF" for x in ("WWWWWWWWWWW" + c, "+")][:-1])
ls = wrap(f"sous {COMB}, x = 3,00{NB}m", "Carlito-Bold", 7.3, 300.0)
chk(f"repli de secours : une combinaison liée par insécables plus large que la ligne se coupe à ses insécables, après un "
    f"signe ({len(ls)} lignes)", len(ls) >= 2 and all(string_width(x, "Carlito-Bold", 7.3) <= 300.0 for x in ls)
    and all(x.rstrip(",").endswith("+") or x == ls[-1] for x in ls[1:-1] + ls[:1][1:]) and not any(
        x.lstrip().startswith("+") for x in ls), ls)
chk("… et aucun mot n'est coupé : chaque morceau de la combinaison est lu entier",
    all(("WWWWWWWWWWW" + c) in " ".join(ls).replace(NB, " ").split() or ("WWWWWWWWWWW" + c + ",") in " ".join(ls).replace(NB, " ").split()
        for c in "BCDEF"), ls)
ls = wrap("Ductilité_non_assurée_un_mot_très_long", "Carlito", 8.0, 30.0)
chk("un mot seul plus large que sa ligne reste entier (jamais dans un mot)", ls == ["Ductilité_non_assurée_un_mot_très_long"], ls)
# un texte sans coupure interdite se replie exactement comme avant (le glouton d'avant, mot à mot)


def avant(s, f, size, width):
    words, lines, cur = [w for w in s.split(" ") if w], [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if string_width(t, f, size) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


PROSE = ("Les charges variables sont pondérées sur toute la longueur de la travée, comme le prévoit la méthode retenue "
         "pour ce calcul, et la note reprend chaque vérification dans l'ordre des éléments physiques de la barre.")
LARGEURS = range(60, 420, 7)
memes = [w for w in LARGEURS if wrap(PROSE, "Carlito", 7.6, w) != avant(PROSE, "Carlito", 7.6, w)]
chk(f"un texte sans coupure interdite se replie exactement comme avant ({len(LARGEURS)} largeurs)", not memes, memes[:5])


def avant_riche(s, font, size, ms, width):
    """``riche.envelopper`` d'avant la règle (le glouton jeton à jeton)."""
    sp = string_width(" ", font, size)
    lignes, cur, wcur = [], [], 0.0
    for j in RI.jetons(s):
        w = RI._w(j, font, size, ms)
        if cur and wcur + w > width + 0.01:
            lignes.append(cur)
            cur, wcur = [], 0.0
        cur.append(j)
        wcur += w + (sp if j[2] else 0.0)
    if cur:
        lignes.append(cur)
    return lignes


PROSE_R = ("La charge linéaire $q_h$ agit sur toute la longueur de la main courante, et la contrainte $σ_{adm}$ reste "
           "celle de la méthode retenue pour ce garde-corps, comme le prévoit la note de la barre.")
memes_r = [w for w in LARGEURS if RI.envelopper(PROSE_R, "Carlito", 7.6, MS, w) != avant_riche(PROSE_R, "Carlito", 7.6, MS, w)]
chk(f"… le texte riche aussi ({len(LARGEURS)} largeurs)", not memes_r, memes_r[:5])
# le texte riche : la même règle (convention TETE), jamais entre deux jetons collés (« $L$/2 » est un mot)
lr = RI.envelopper("la portée de calcul vaut $L$/2 = 450 mm pour la console", "Carlito", 7.6, MS,
                   RI.largeur("la portée de calcul vaut $L$/2", "Carlito", 7.6, MS) + 2)
tl = [RI.texte_jetons(x) for x in lr]
chk(f"riche.envelopper : jamais entre deux jetons collés, jamais une valeur séparée de son « = » ({' ⏎ '.join(tl)})",
    not any(x.endswith("$L$") for x in tl) and any("$L$/2" in x for x in tl) and not any(x.endswith("=") for x in tl[:-1])
    and any("= 450 mm" in x for x in tl), tl)
lr = RI.envelopper("contrainte de la soudure à l'ELS ($k$ = 100 kg/(mm·cm)) ; la note la reprend", "Carlito", 7.6, MS,
                   RI.largeur("contrainte de la soudure à l'ELS ($k$", "Carlito", 7.6, MS) + 1)
tl = [RI.texte_jetons(x) for x in lr]
chk(f"riche.envelopper : « ($k$ » ne finit pas une ligne devant « = 100 … » ({' ⏎ '.join(tl)})",
    not any(x.endswith("($k$") for x in tl[:-1]), tl)

# ------------------------------------------------------------------ 3 bis. le DERNIER CRAN du repli de secours (R3)
# Décision R3 du chef de lot (18/12/2026) : une note ne doit jamais être refusée parce qu'une formule ne tient pas dans sa
# colonne. Une formule d'un seul tenant plus large que sa ligne se coupe après un signe de produit (« · », « × ») du niveau
# de parenthèses le plus bas, puis, à défaut, après « / » ; jamais dans un nom ; le signe finit la ligne (Doc.wrap, D1).
# Les deux formules de la sonde « ppMz » (poteau en flexion déviée) à la largeur de la colonne « formule » des notes A3 :
# 158,4 pt (page 1 : cadre de 400,3 pt) et 146,6 pt (page de suite : 372,9 pt), à 7,6 pt.
W_FORMULE = (158.3785039370079, 146.5856692913386)
# (à 158,4 pt, « 0,5·aLT·…·Mz,Ed/Mpl,z,Rd » tient seul sur sa ligne : il n'est pas coupé — une ligne qui tient ne change pas)
CRAN = [("bLT = 0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd",
         {W_FORMULE[0]: ["bLT =", "0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd"],
          W_FORMULE[1]: ["bLT = 0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·", "Mz,Ed/Mpl,z,Rd"]}),
        ("dLT = 2·aLT·λ̄0/(0,1 + λ̄z⁴)·My,Ed/(Cmy·χLT·Mpl,y,Rd)·Mz,Ed/(Cmz·Mpl,z,Rd)",
         {w: ["dLT = 2·aLT·λ̄0/(0,1 +", "λ̄z⁴)·My,Ed/(Cmy·χLT·Mpl,y,Rd)·", "Mz,Ed/(Cmz·Mpl,z,Rd)"] for w in W_FORMULE})]
NOMS_CRAN = ("Mpl,y,Rd", "Mpl,z,Rd", "My,Ed", "Mz,Ed", "χLT", "aLT", "Cmy", "Cmz", "λ̄0²", "λ̄z⁴")


def cran(sorties=None):
    """Les écarts du dernier cran sur les deux formules (``sorties`` : les lignes, pour le message)."""
    out = []
    for txt, attendus in CRAN:
        for w in W_FORMULE:
            ls = wrap(txt, "Carlito", 7.6, w)
            if sorties is not None:
                sorties.append(ls)
            if ls != attendus[w]:
                out.append((w, "lignes", ls))
            if any(string_width(x, "Carlito", 7.6) > w + 0.01 for x in ls):
                out.append((w, "une ligne sort de sa colonne", ls))
            if " ".join(ls).replace("· ", "·") != txt:
                out.append((w, "le texte recollé n'est pas la formule", ls))
            if any(n in txt and not any(n in x for x in ls) for n in NOMS_CRAN):
                out.append((w, "un nom coupé", ls))
            if any(JC.juger("wrap", a, b) for a, b in zip(ls, ls[1:])):
                out.append((w, "le juge de la garde y voit une faute", ls))
    return out


vus_ = []
e_ = cran(vus_)
chk("R3 — le dernier cran : « bLT = … » et « dLT = … », d'un seul tenant, coupés après le « · » du niveau de parenthèses le "
    f"plus bas (le signe finit la ligne), chaque ligne dans la colonne, aucun nom coupé, le juge d'accord ({vus_[0]} ; "
    f"{vus_[2]})", not e_, e_)
# … puis « / » à défaut d'un produit au niveau le plus bas ; dans la parenthèse ensuite, à ses produits ; un mot sans
# signe reste entier
ls = wrap("Wpl,y/(Mcr·γM1·Ncr,z·Iω·Iz·It·Iy·kc)", "Carlito", 7.6, 70.0)
chk(f"R3 — sans produit au niveau le plus bas, après « / », puis aux produits de la parenthèse ({' ⏎ '.join(ls)})",
    ls[0] == "Wpl,y/" and len(ls) >= 3 and all(x.endswith("·") for x in ls[1:-1])
    and all(string_width(x, "Carlito", 7.6) <= 70.01 for x in ls) and "".join(ls) == "Wpl,y/(Mcr·γM1·Ncr,z·Iω·Iz·It·Iy·kc)", ls)
ls = wrap("Ductilité_non_assurée_un_mot_très_long", "Carlito", 8.0, 30.0)
chk("R3 — un mot sans signe plus large que sa ligne reste entier (jamais dans un nom)",
    ls == ["Ductilité_non_assurée_un_mot_très_long"], ls)
# le texte riche (béton, bois, garde-corps…) : le même cran, sa convention — le signe OUVRE la ligne suivante (D1)
TR = "le terme vaut 0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd dans l'âme"
W_R = RI.largeur("0,5·aLT·λ̄0²·My,Ed/(χLT·Mpl,y,Rd)", "Carlito", 7.6, MS) + 3
lr = [RI.texte_jetons(x) for x in RI.envelopper(TR, "Carlito", 7.6, MS, W_R)]
chk(f"R3 — riche.envelopper : la formule coupée AVANT son « · » (il ouvre la ligne suivante), chaque ligne dans sa largeur, "
    f"le texte recollé intact ({' ⏎ '.join(lr)})",
    any(x.startswith("·Mz,Ed") for x in lr) and all(RI.largeur(x, "Carlito", 7.6, MS) <= W_R + 0.01 for x in lr)
    and " ".join(lr).replace(" ·", "·") == TR, lr)


def sans_cran(f, *a):
    vrai = CP._dernier_cran
    CP._dernier_cran = lambda *x, **k: None
    try:
        return f(*a)
    finally:
        CP._dernier_cran = vrai


# une ligne qui tient ne change pas : la règle avec ou sans le dernier cran replie à l'identique tout texte dont aucun mot ne
# dépasse — balayé sur des formules réelles des notes A3 (gauches et substitutions), de 60 à 420 pt
FORMULES_A3 = [t for t, _a in CRAN] + [
    "Σ = NEd/(χy·NRk/γM1) + kyy·My,Ed/(χLT·My,Rk/γM1)",
    "= 400/(0,7559 × 1835/1) + 1,211 × 45/(0,8899 × 151/1)",
    "Cyy = 1 + (wy − 1)·((2 − 1,6/wy·Cmy²·λ̄max − 1,6/wy·Cmy²·λ̄max²)·npl − bLT)",
    "= (−106,6/(235/1))² + (34,62/(235/1))² − (−106,6/(235/1)) × (34,62/(235/1)) + 3 × (34,74/(235/1))²",
    "kzy = Cmy·CmLT·μz/(1 − NEd/Ncr,y)/Czy·0,6·√(wy/wz)", PROSE]
changes, debordaient = [], 0
for t in FORMULES_A3:
    for w in LARGEURS:
        avant_ = sans_cran(wrap, t, "Carlito", 7.6, w)
        apres_ = wrap(t, "Carlito", 7.6, w)
        if all(string_width(x, "Carlito", 7.6) <= w + 0.01 for x in avant_):
            if apres_ != avant_:
                changes.append((w, t[:30], avant_, apres_))
        else:
            debordaient += 1
chk(f"R3 — une ligne qui tient ne change pas : {len(FORMULES_A3)} textes × {len(LARGEURS)} largeurs, identiques avec et sans le "
    f"dernier cran partout où rien ne dépassait ({debordaient} replis qui dépassaient : seuls ceux-là changent)",
    not changes and debordaient > 0, changes[:3])
e_m = sans_cran(cran)
chk(f"mutation — le dernier cran retiré : les deux formules sortent de leur colonne, le contrôle rougit ({len(e_m)} écarts)",
    any(x[1] == "une ligne sort de sa colonne" for x in e_m), e_m[:2])

# ------------------------------------------------------------------ 3 ter. l'EXCEPTION du cartouche (décision D6 ; constat
# de relecture du 18/12/2026) : seul un champ LIBRE, déclaré par la mise en page qui le pose (le relevé le porte), abrégé
# par « … » et écrit en entier en page 1, est excusé — un texte que le site compose, tronqué, reste une faute même si ses
# morceaux se lisent en page 1 ; un champ libre absent de la page 1 aussi.


def exception_ecarts():
    return [(t["complet"], t["libre"], att, JC.excuse(t, g)) for t, g, att in JC.CAS_EXCEPTION if JC.excuse(t, g) != att]


chk(f"l'exception du cartouche : {len(JC.CAS_EXCEPTION)} cas (un champ libre déclaré et écrit en page 1 excusé ; non "
    "déclaré, ou un texte composé dont les morceaux sont en page 1, ou un champ absent de la page 1 : une faute)",
    not exception_ecarts() and sum(1 for _t, _g, a in JC.CAS_EXCEPTION if a) >= 1
    and sum(1 for _t, _g, a in JC.CAS_EXCEPTION if not a) >= 3, exception_ecarts())
_vrai_excuse, _vrais_champs = JC.excuse, JC.champs_ecrits
JC.excuse = lambda t, g: JC.champs_ecrits(t["complet"], g)                 # (l'exception d'avant : sans la déclaration)
_m7 = exception_ecarts()
JC.excuse = _vrai_excuse
JC.champs_ecrits = lambda complet, garde: True                             # (M11 : tout excuser)
_m11 = exception_ecarts()
JC.champs_ecrits = _vrais_champs
chk(f"mutations — l'exception sans la déclaration du champ libre (M7) : {len(_m7)} cas rougissent ; « champ par champ » "
    f"neutralisé (M11) : {len(_m11)}", bool(_m7) and bool(_m11), (_m7, _m11))
# le relevé porte la nature : kit.fit et riche.ajuster la déclarent (``libre``)
from ndc_pdf import releve_textes as RT  # noqa: E402
with RT.allume() as _r:
    K.fit("Halle A · Lot gros œuvre — bâtiment B2", "Carlito", 8, 40, libre=True)
    K.fit("en L : 3,60 m en 4 travées de 0,90 m", "Carlito", 8, 40)
    RI.ajuster("Halle A · Lot gros œuvre — bâtiment B2", "Carlito", 8, MS, 40, libre=True)
chk("le relevé porte la nature de chaque troncature (kit.fit, riche.ajuster : « libre » déclaré, sinon non)",
    [t["libre"] for t in _r.tronques] == [True, False, True], _r.tronques)

# ------------------------------------------------------------------ 4. mutations : la table rougit


def sans(*raisons):
    """La règle mutée : les motifs ``raisons`` ne sont plus des coupures interdites."""
    vrai = CP.motif

    def mute(mots, i, convention=CP.FIN):
        m = vrai(mots, i, convention)
        return None if m in raisons else m
    return mute


MUTATIONS = {
    "sans « nombre + mot »": sans("entre un nombre et son mot"),
    "sans les désignations": sans("entre une désignation et son numéro"),
    "sans « relation + valeur » (ni relation en fin de ligne)": sans("après une relation (elle ouvre la ligne suivante)"),
    "sans « = valeur »": sans("après « = » devant une valeur"),
    "sans la valeur écrite par son calcul (l'expression numérique, le vecteur)": None,
    "sans les milliers": sans("dans les milliers d'un nombre"),
    "sans la chaîne d'égalités (R11)": sans(CP.MOTIF_CHAINE),
    "sans la convention de chaque fonction": sans("avant × + − (le signe finit la ligne)",
                                                   "après × + − (le signe ouvre la ligne suivante)"),
}
vrai_motif = CP.motif
vraie_expression = CP.est_expression_numerique
rouges = {}
for nom, m in MUTATIONS.items():
    if m is None:                                       # (la clause de l'expression numérique retirée de LA règle)
        CP.est_expression_numerique = lambda mots, k: False
    else:
        CP.motif = m
    try:
        rouges[nom] = len(ecarts(jouer_table())[0])
    finally:
        CP.motif = vrai_motif
        CP.est_expression_numerique = vraie_expression
for k_, v_ in rouges.items():
    print(f"        mutation « {k_} » → {v_} paire(s) jugée(s) autrement")
chk(f"mutations : chacune des {len(MUTATIONS)} fait rougir la table", all(rouges.values()), rouges)

# --------------------------------------------------------------------- 5. l'écart d'une colonne ne coupe rien de plus
# (31/12/2026, TROUVÉ en comparant les notes à celles du site en ligne : l'écart entre un nombre et le texte de la colonne
#  suivante coupait « NON OK » en deux lignes, et cinq notes d'assemblage gagnaient une page)
from types import SimpleNamespace  # noqa: E402
from ndc_pdf import charte as CHARTE  # noqa: E402

LARGE = string_width("sans donnée", CHARTE.TEXTE, 7.0) + 4.0     # (la marge du kit) la colonne où ces mots tiennent tout juste


def poses(largeur):
    """[(texte, écart au bord de sa colonne)] des textes à gauche d'un tableau « nombre | texte » du kit."""
    vus, vrai = [], RI.dessiner
    RI.dessiner = lambda d_, x, y, ligne, *a_, **k_: (vus.append((RI.texte_jetons(ligne), round(x - 100.0, 1))), vrai(d_, x, y, ligne, *a_, **k_))[1]
    encres = dict.fromkeys(("ink", "mut", "acc", "rule", "ok", "ko"), "#000000")
    try:
        K.table(K.Doc(None, (300, 200)), K.Frame(50.0, 190.0, 50.0 + largeur, 10.0), [("T", 50.0, "right"), ("Source", largeur, "left")],
                [(("num", "7,6"), ("lab", "sans donnée"))], SimpleNamespace(f_b=CHARTE.TEXTE, **encres), 7.0, 9.0, ms=lambda col: MS)
    finally:
        RI.dessiner = vrai
    return [v for v in vus if v[0] not in ("T", "Source")]


vus = {e: poses(LARGE + e) for e in (0.1, 3.0, 5.0, 20.0)}
chk("l'écart d'une colonne de tableau (kit.ECART_COL) : 7 pt quand la place y est, moins sinon — « sans donnée » reste sur une ligne",
    vus == {0.1: [("sans donnée", 0.0)], 3.0: [("sans donnée", 2.8)], 5.0: [("sans donnée", 4.9)], 20.0: [("sans donnée", K.ECART_COL)]}, vus)
vraie_regle, K.ecart_col = K.ecart_col, lambda plis: K.ECART_COL
chk("mutation — l'écart pris sans regarder : « sans » et « donnée » se lisent sur deux lignes", len(poses(LARGE + 3.0)) == 2)
K.ecart_col = vraie_regle

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
