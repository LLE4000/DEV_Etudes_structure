# -*- coding: utf-8 -*-
"""LES ÉCRIVAINS DU KIT DES FORMULES, figés à l'octet (lot DH, étape 5, S3 points 7, 7 bis et 10 — décisions du bureau du
23/12/2026) : ce qu'une ligne de calcul imprime, la même à l'écran et dans la note.

1. UNE PETITE VALEUR CALCULÉE garde trois chiffres utiles (``acier.ecriture.decimales_utiles``, ``calculee``) : au moins ses
   décimales, au moins trois chiffres significatifs — « 0,0675 », jamais « 0,07 » ; l'écriture s'arrête quand elle est exacte
   (« 0,20 ») ; le bruit d'un calcul nul reste « 0,00 ». Le RÉSULTAT d'une ligne (``substitution.imprime``) et un terme trop
   petit pour quatre décimales (``substitution.decimales``) la suivent : la ligne suivante, qui reprend le résultat, écrit le
   même nombre.
2. LES MILLIERS à l'espace fine insécable, comme les tableaux (``acier.ecriture.milliers``) : le kit (``substitution.fmt``), les
   formules des barres, celles du béton (``ndc_pdf.data.fn``), les saisies des assemblages, l'écrivain des soudures et du
   garde-corps ; une constante du gabarit aussi (« 22 000·((fck + 8)/10)^0,3 »).
3. LES LECTEURS d'un nombre imprimé relisent les milliers : chaque valeur écrite se relit à son arrondi ; les arguments d'un min ou
   d'un max se séparent par « ; » (``ndc_pdf.riche.arguments``) ; une valeur comparée que dix décimales ne départagent pas de sa
   limite s'écrit comme elle, jamais « 30,000000 » contre « 30 ».
4. DES MUTATIONS : un écrivain sans milliers, un résultat à décimales fixes, un lecteur qui ne connaît pas l'espace fine, des
   arguments à la virgule.

    /usr/bin/python3.12 tests/test_ecritures_kit.py            (quelques secondes)
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import ecriture as EC  # noqa: E402
from acier import substitution as SU  # noqa: E402
from acier.assemblages import ed_saisi as ES  # noqa: E402
from acier.barre import ecriture as BE  # noqa: E402
from acier.note_a3 import developpement as D  # noqa: E402
from acier.soudures import affichage as AF  # noqa: E402
from ndc_pdf import data as ND  # noqa: E402
from ndc_pdf import riche as RI  # noqa: E402

OK, KO = [], []
F, M = "\u202f", "\u2212"            # l'espace fine insécable (les milliers), le signe moins


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else "\n        | " + str(info)[:3000].replace("\n", "\n        | ")))


def table(nom, f, cas):
    """Chaque (entrée, sortie attendue) de ``cas`` : ``f(*entrée)`` écrit EXACTEMENT la sortie."""
    faux = [(e, f(*e), s) for e, s in cas if f(*e) != s]
    chk(f"{nom} : {len(cas)} sorties figées à l'octet", not faux, faux)


# ====================================================================== 1. trois chiffres utiles
table("une valeur calculée (ecriture.calculee) : ses décimales au moins, trois chiffres utiles au moins", EC.calculee, [
    ((0.0675, 2), "0,0675"), ((-0.825, 2), M + "0,825"), ((12.345, 2), "12,35"), ((0.2, 2), "0,20"), ((0.0, 2), "0,00"),
    ((1e-13, 2), "0,00"), ((-1e-13, 2), "0,00"), ((0.00686, 3), "0,00686"), ((5.0, 1), "5,0"), ((0.8081, 1, 2), "0,808"),
    ((2.8449, 1, 2), "2,8"), ((None, 2), "—"), ((float("inf"), 2), "—")])
table("les décimales d'une valeur calculée (ecriture.decimales_utiles)", EC.decimales_utiles, [
    ((0.0675, 2), 4), ((0.825, 2), 3), ((12.345, 2), 2), ((0.2, 2), 2), ((0.0, 3), 3), (("x", 1), 1), ((0.0213, 1, 2), 4),
    ((1e-6, 4), 4), ((1.2e-5, 4), 6)])                   # le plancher d'un bras nul au moteur (1e-6 mm) : « 0 »
table("un TERME du kit (substitution.fmt, sans décimales données) : quatre chiffres significatifs, une petite valeur trois", SU.fmt, [
    ((94.0812,), "94,08"), ((0.8333333,), "0,8333"), ((0.05,), "0,05"), ((0.050625,), "0,0506"), ((0.00686,), "0,00686"),
    ((0.0090487,), "0,00905"), ((0.0089584,), "0,00896"), ((2.0,), "2"), ((-37.5,), M + "37,5"), ((0,), "0"), ((None,), "—"),
    ((float("nan"),), "—"), ((1e-6,), "0"), ((1.2e-5,), "0,000012")])
table("un RÉSULTAT du kit (substitution.imprime) : nd décimales au moins, trois chiffres utiles au moins", SU.imprime, [
    ((0.00686, 3), "0,00686"), ((0.050625, 3), "0,0506"), ((0.343, 2), "0,343"), ((5.868, 1), "5,87"), ((37.5, 1), "37,5"),
    ((83.6123, 0), "83,6"), ((140.0, 1), "140"), ((153.21, 1), "153,2"), ((0.0, 2), "0"), ((None, 2), "—"), ((94.0812, None), "94,08")])
_m = SU.Sub("M_h", "q*L**2/8", dict(q=("q", 0.5), L=("L", 0.9)), 0.050625, "kN·m", 3)
_w = SU.Sub("σ", "Mh*1e6/W", dict(Mh=("M_h", 0.050625), W=("W", 1200.0)), 42.1875, "N/mm²", 1)
chk("la ligne écrit son résultat comme la ligne suivante le reprend : « M_h = … = 0,0506 kN·m », puis « σ = 0,0506 × 10⁶/1 200 »",
    SU.resultat(_m) == "0,0506 kN·m" and SU.numerique(_w) == f"0,0506 × 10⁶/1{F}200", (SU.resultat(_m), SU.numerique(_w)))

# ====================================================================== 2. les milliers à l'espace fine
table("les milliers d'un nombre écrit (ecriture.milliers) ; tout autre texte tel quel", EC.milliers, [
    (("1437,9",), f"1{F}437,9"), (("-4300,0",), f"-4{F}300,0"), ((M + "4300,0",), f"{M}4{F}300,0"), (("2065718",), f"2{F}065{F}718"),
    (("999,96",), "999,96"), (("1000",), f"1{F}000"), (("0,12345",), "0,12345"), (("—",), "—"), (("> 999 %",), "> 999 %"),
    ((f"1{F}004",), f"1{F}004"), (("",), "")])
table("un terme et un résultat du kit", SU.fmt, [
    ((1004.0,), f"1{F}004"), ((1437.93, 1), f"1{F}437,9"), ((-10938.4, 0), f"{M}10{F}938"), ((210000,), f"210{F}000"),
    ((999.96, 1), f"1{F}000"), ((999.94, 1), "999,9")])
table("une formule des barres (barre.ecriture.nombre)", BE.nombre, [
    ((1457.04, 1), f"1{F}457"), ((-1457.04, 2), f"{M}1{F}457,04"), ((210000.0,), f"210{F}000"), ((278.725, 3), "278,725"), ((None,), "—")])
table("une formule du béton (ndc_pdf.data.fn)", ND.fn, [((8800.0, 0), f"8{F}800"), ((-1500.25, 1), f"{M}1{F}500,2"), ((331.4, 0), "331")])
table("une saisie dans une formule du béton (ndc_pdf.data.saisie_f)", ND.saisie_f, [((1000,), f"1{F}000"), ((60.5,), "60,5"), ((-2.0,), M + "2")])
table("une saisie des assemblages (ed_saisi.saisie)", ES.saisie, [((4300.0, 1), f"4{F}300,0"), ((190.5,), "190,5"), ((1567.4, 1), f"1{F}567,4")])
table("un résultat des soudures et du garde-corps (affichage.nombre)", AF.nombre, [((1250.4, 0), f"1{F}250"), ((0.0675, 2), "0,0675")])
table("une saisie relue (affichage.saisie)", AF.saisie, [((1190.0,), f"1{F}190"), ((37.5,), "37,5"), ((-1200.5,), f"{M}1{F}200,5")])
table("un effort relu (affichage.effort)", AF.effort, [((1200.125, 1), f"1{F}200,125"), ((12345.6789, 1), f"12{F}345,7"), ((80.0, 1), "80,0")])
table("une valeur comparée à sa limite (affichage.ecart)", AF.ecart, [
    ((1000.04371, 1000.0), f"1{F}000,04"), ((1200.0004, 1200.0), f"1{F}200,0004"), ((1190.0, 1200.0), f"1{F}190")])
_ecm = SU.Sub("Ecm", "22000*((fck + 8)/10)**0.3", dict(fck=("fck", 30.0)), 32836.568, "N/mm²")
chk("une CONSTANTE du gabarit et le résultat : « Ecm = 22 000·((fck + 8)/10)^0,3 = 22 000 × ((30 + 8)/10)^0,3 = 32 837 N/mm² »",
    SU.rendre(_ecm) == f"Ecm = 22{F}000·((fck + 8)/10)^0,3 = 22{F}000 × ((30 + 8)/10)^0,3 = 32{F}837 N/mm²", SU.rendre(_ecm))
_fixe = D.SubFixe("x", "0.6*fub/g", dict(fub=("fub", 1000.0, 0), g=("γM2", 1.25, 2)), 480.0, "N/mm²", 1)
_dix = SU.Sub("N", "A*fy*1e5/I", dict(A=("A", 12345.0), fy=("fy", 235.0), I=("I", 2.0e8)), 1450.5, "kN")
chk("la note A3 : un terme à décimales fixes (« 0,6 × 1 000/1,25 ») et un facteur « 10⁵ » reprennent leur place (leurs entiers "
    "repères sont cherchés tels que le kit les écrit)",
    D.colonnes(_fixe)[1] == f"= 0,6 × 1{F}000/1,25" and D.colonnes(_dix)[1] == f"= 12{F}345 × 235 × 10⁵/200{F}000{F}000",
    (D.colonnes(_fixe), D.colonnes(_dix)))

# ====================================================================== 3. un nombre écrit se relit
GRILLE = [0.0, 0.00686, 0.0675, 0.343, 9.99, 37.5, 278.725, 999.94, 999.96, 1004.0, 1437.9, 10938.4, 210000.0, 1234567.8, 50127056.0]
GRILLE += [-x for x in GRILLE if x]


def _relus(ecrire, lire):
    """Les valeurs que ``lire`` ne relit pas à l'arrondi que ``ecrire`` a écrit."""
    faux = []
    for x in GRILLE:
        s = ecrire(x)
        nd = len(s.partition(",")[2])
        try:
            v = lire(s)
        except ValueError as e:
            v = str(e)
        if not isinstance(v, float) or abs(v - x) > 0.5 * 10 ** -nd * (1 + 1e-9) + 1e-12:
            faux.append((x, s, v))
    return faux


for nom_, ecrire_, lire_ in (("le kit (fmt, nombre)", SU.fmt, SU.nombre), ("les barres (nombre, _lu)", BE.nombre, BE._lu),
                             ("le lecteur partagé (ecriture.lu) sur le kit", SU.fmt, EC.lu),
                             ("le lecteur partagé sur l'écrivain des soudures", lambda x: AF.nombre(x, 1), EC.lu)):
    chk(f"chaque valeur écrite se relit à son arrondi : {nom_}, {len(GRILLE)} valeurs", not _relus(ecrire_, lire_), _relus(ecrire_, lire_)[:4])
_sub = SU.Sub("f", "P*H**3/(3*E*I)", dict(P=("P", 514.3), H=("H", 1100.0), E=("E", 210000.0), I=("I", 135622.0)), 8.0117, "mm", 2)
chk("une formule imprimée, réévaluée sur ses nombres imprimés, redonne son résultat (« 514,3 × 1 100³/(3 × 210 000 × 135 622) »)",
    SU.verifier(_sub)[0] and SU.numerique(_sub) == f"514,3 × 1{F}100³/(3 × 210{F}000 × 135{F}622)", (SU.verifier(_sub), SU.numerique(_sub)))

# ====================================================================== 3 bis. les arguments d'un min, d'un max ; le bruit d'un calcul
_ARG = [(("max(0,0183, 0,5827, 0,6373)",), "max(0,0183 ; 0,5827 ; 0,6373)"),                      # (garde-corps, page 1)
        (("max(69/3, 34/3 + 200/2/450/100)",), "max(69/3 ; 34/3 + 200/2/450/100)"),                # (fondations de grue)
        (("max(|474 + 11,25 × 0,8 − 516,53|, |8,0948 − 11,25 × 0,8|)",), "max(|474 + 11,25 × 0,8 − 516,53| ; |8,0948 − 11,25 × 0,8|)"),
        (("min(150, 2 × min(2 × π × 30,47, 4 × 30,47 + 1,25 × 25))",), "min(150 ; 2 × min(2 × π × 30,47 ; 4 × 30,47 + 1,25 × 25))"),
        (("min((a + b), c)/d, puis e",), "min((a + b) ; c)/d, puis e"),                              # hors du min : la virgule reste
        (("0,45 × 1,5",), "0,45 × 1,5"), (("min(1 ; 0,9)",), "min(1 ; 0,9)"), (("",), "")]
table("les arguments d'un min ou d'un max dans une formule composée (riche.arguments) : « ; », la virgule est décimale", RI.arguments, _ARG)
chk("… la même écriture que les notes A3 de l'acier (developpement._sep) sur les mêmes formules, et ``riche.tex`` l'applique",
    all(D._sep(e[0]) == s for e, s in _ARG if "puis" not in s) and "0,0183 ; 0,5827" in RI.tex(_ARG[0][0][0]), [D._sep(e[0]) for e, _s in _ARG])
table("une valeur comparée que dix décimales ne départagent pas de sa limite (le bruit d'un calcul) s'écrit comme elle", AF.ecart, [
    ((30.0000000000001, 30.0), "30"), ((8.7 - 2 * 3.48, 1.74), "1,74"), ((29.996, 30.0), "29,996"), ((2.9999999, 3.0), "2,9999999")])

# ====================================================================== 4. les mutations
_vrai = RI.arguments
try:
    RI.arguments = lambda s: s
    _virgules = RI.tex(_ARG[0][0][0])
finally:
    RI.arguments = _vrai
chk("mutation : les arguments laissés à la virgule, « max(0,0183, 0,5827, 0,6373) » revient (rouge)", "0,0183, 0,5827" in _virgules, _virgules)
_vrais = SU.EC.milliers, SU.EC.decimales_utiles
try:
    SU.EC.milliers = lambda s: str(s)
    _colle = SU.fmt(1437.93, 1), BE.nombre(1457.04, 1), ND.fn(8800.0, 0), ES.saisie(4300.0, 1), AF.saisie(1190.0)
finally:
    SU.EC.milliers = _vrais[0]
try:
    SU.EC.decimales_utiles = lambda x, nd, seuil=3: nd
    _court = SU.imprime(0.00686, 3), AF.nombre(0.0675, 2)
finally:
    SU.EC.decimales_utiles = _vrais[1]
chk("mutation : l'écrivain des milliers retiré, chaque écrivain rougit (« 1437,9 », « 1457 », « 8800 », « 4300,0 », « 1190 ») — UNE source",
    _colle == ("1437,9", "1457", "8800", "4300,0", "1190"), _colle)
chk("mutation : des décimales fixes, la flèche d'une console s'écrit « 0,007 » et le moment « 0,07 » (rouge)", _court == ("0,007", "0,07"), _court)
chk("mutation : un lecteur qui ne connaît pas l'espace fine ne relit plus la grille (rouge)",
    len(_relus(SU.fmt, lambda s: float(s.replace(M, "-").replace(",", ".")))) >= 8)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
