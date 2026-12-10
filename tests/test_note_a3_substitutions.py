# -*- coding: utf-8 -*-
"""Les VALEURS REMPLACÉES et les LIMITES des notes A3 des assemblages — écrites par le moteur de chaque type
(``<type>/developpement.py``, contrat : ``acier/assemblages/developpement.py``), prouvées ici.

Quatre variantes : doubles cornières poutre–poutre et sur poteau, plat d'âme poutre–poutre et sur poteau. Pour
chacune : le cas par défaut, les exemples publiés et les calculs à la main des bancs (``benchmark.BENCH`` et
``VALID``), et les cas gelés des suites du moteur (tests/ref_plat_ame.json, ref_fpc.json, ref_dcc.json,
ref_doubles_cornieres.json, et les 31 cas du corrigé acier/reference/reference_double_corniere.json, sur SON
matériau) ; et des CAS DE COUVERTURE pour les chemins que ceux-là n'ouvrent pas (assemblage long, section ABCD
réduite, deux files et grugeage court, cornières soudées en chaînage) — chacun contrôle qu'il ouvre le sien, et chaque
vérification de chaque moteur est développée au moins une fois.

Chaque garantie rougit si on la retire :
  1. SUBSTITUTIONS : la colonne « valeurs remplacées » de chaque ligne (``developpement.colonnes(s)[1]``), relue
     comme un lecteur la lit — virgule décimale, ×, /, √, ², ³, 10³, 10⁶, |…|, π, min(… ; …) — et ÉVALUÉE par
     l'évaluateur de ce fichier (indépendant du moteur), redonne le résultat du moteur à l'arrondi d'affichage près :
     l'écart ne dépasse pas l'effet de l'arrondi des nombres imprimés (chaque nombre déplacé d'un demi-chiffre de
     son impression, quatre chiffres significatifs) plus un demi-chiffre du résultat affiché.
  2. CHAQUE VÉRIFICATION ACTIVE a son développement : une ligne « où / quoi », des lignes, et une dernière ligne dont
     le sollicitant, le résistant et le taux sont ceux du moteur (``c.Ed``, ``c.Rd``, ``c.eta``, à l'identique) ;
     au moins une substitution, sauf les critères sans formule (gorge minimale), nommés.
  3. COHÉRENCE : un symbole écrit dans une substitution porte la valeur imprimée par sa propre ligne.
  4. LIMITES : chaque limite (fy/γM0, fy/(√3·γM0), fu/γM2, αv·fub/γM2, fvw,d…) évaluée redonne la sienne.
  5. MUTATIONS : une substitution faussée d'un chiffre rougit — le premier chiffre (+1) du nombre le plus influent
     de chaque ligne, puis le premier chiffre (±4) de chaque résultat ; aucune ne passe. Un gabarit faussé (un
     facteur d'unité) et une valeur faussée (une aire) rougissent aussi.
  6. NE RIEN CHANGER : les fichiers du développement ne sont lus ni par l'écran ni par la note A4 (l'empreinte de
     calcul des modules du site et la référence gelée n'en dépendent pas).

Lancement : /usr/bin/python3.12 tests/test_note_a3_substitutions.py (depuis la racine).
"""
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.assemblages import developpement as D  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres.formules import terme as FO_terme  # noqa: E402
from acier.assemblages import materiau as MT  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import (moteur as M_DC, benchmark as B_DC,  # noqa: E402
                                                               developpement as DV_DC)
from acier.assemblages.poutre_poutre.doubles_cornieres.parite import materiau_du_corrige  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import moteur as M_PA, benchmark as B_PA, developpement as DV_PA  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import (moteur as M_DCP, benchmark as B_DCP,  # noqa: E402
                                                                      developpement as DV_DCP)
from acier.assemblages.poutre_poteau.plat_ame_poteau import (moteur as M_PAP, benchmark as B_PAP,  # noqa: E402
                                                             developpement as DV_PAP)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


# ======================================================================== l'évaluateur INDÉPENDANT d'une chaîne imprimée
_NOMBRE = re.compile(r"(?<![\w,.])(\d+(?:,\d+)?)")
_ENV = dict(sqrt=math.sqrt, min=min, max=max, abs=abs, pi=math.pi)


def en_python(texte):
    """« = 0,6 × 800 × 245/1,25/10³ » → « 0.6 * 800 * 245/1.25/(1000) » ; chaque nombre IMPRIMÉ devient une variable
    ``x0, x1…`` (rend l'expression et la liste des nombres)."""
    t = texte.strip()
    if t.startswith("= "):
        t = t[2:]
    t = re.sub(r"(?<![\d,])10³", "(K3)", t)
    t = re.sub(r"(?<![\d,])10⁶", "(K6)", t)
    t = t.replace("√3", "sqrt(R3)").replace("√(", "sqrt(")
    t = re.sub(r"\|([^|]*)\|", r"abs(\1)", t)
    t = t.replace("π", "pi").replace("^", "**")
    nombres = []

    def var(m):
        nombres.append(m.group(1))
        return "x" + str(len(nombres) - 1)
    t = _NOMBRE.sub(var, t)
    t = (t.replace("²", "**2").replace("³", "**3").replace("⁴", "**4").replace("×", "*").replace("·", "*")
         .replace("−", "-").replace(" ; ", ", "))
    return t, nombres


def _valeur_imprimee(s):
    return float(s.replace(",", "."))


def _delta(s):
    """Le demi-chiffre de l'impression d'un nombre : quatre chiffres significatifs (``formules.decimales`` : un entier
    imprimé sans décimale a pu perdre les siennes au-delà de 1 000 ; en deçà, ses zéros ont été ôtés)."""
    x = _valeur_imprimee(s)
    if x == 0:
        return 0.5e-4
    return 0.5 * 10 ** (-max(0, min(4, 3 - int(math.floor(math.log10(abs(x)))))))


class Expression:
    """Une colonne « valeurs remplacées », compilée une fois : sa valeur, et sa sensibilité à l'arrondi des nombres."""

    def __init__(self, texte):
        self.texte = texte
        self.py, self.nombres = en_python(texte)
        self.vars = ["x" + str(i) for i in range(len(self.nombres))]
        self.code = compile("lambda " + ", ".join(self.vars + ["K3=1000", "K6=1000000", "R3=3"]) + ": " + self.py,
                            "<substitution>", "eval")
        self.f = eval(self.code, dict(_ENV, __builtins__={}))              # noqa: S307 — chaînes du moteur
        self.x = [_valeur_imprimee(n) for n in self.nombres]

    def valeur(self, x=None):
        return self.f(*(self.x if x is None else x))

    def sensibilites(self):
        v0 = self.valeur()
        out = []
        for i, n in enumerate(self.nombres):
            x = list(self.x)
            x[i] += _delta(n)
            try:
                out.append(abs(self.valeur(x) - v0))
            except (ZeroDivisionError, ValueError):
                out.append(float("inf"))
        return out


def unite_affichee(s):
    """Un chiffre du résultat tel qu'il est imprimé (``developpement.resultat_a3``) : quatre chiffres significatifs (un
    entier imprimé « 2 » est « 2,000 » sans ses zéros) ; taux : 0,1 %."""
    if s.nd == -1:
        return 1e-3
    if not s.res:
        return 1e-4
    return 10 ** (-max(0, min(4, 3 - int(math.floor(math.log10(abs(s.res)))))))


def tolerance(s, e):
    """L'arrondi d'affichage : l'effet de l'arrondi de chaque nombre imprimé (×1,5 pour la non-linéarité) et un
    demi-chiffre du résultat affiché ; d'un TAUX, un chiffre de plus — le décalage que la bande de couleur impose
    (``developpement.taux_vu``, la règle de l'écran du site : 100,02 % NON OK s'écrit 100,1 %)."""
    return 1.5 * sum(e.sensibilites()) + (1.5 if s.nd == -1 else 0.5) * unite_affichee(s) + 1e-9 * abs(s.res)


def mesurable(s):
    return s.template and s.res is not None and math.isfinite(s.res) and abs(s.res) < 1e8


def _muter(n):
    """Le nombre imprimé ``n`` faussé d'un chiffre : son premier chiffre significatif + 1 (9 → 8)."""
    for i, ch in enumerate(n):
        if ch.isdigit() and ch != "0":
            nouveau = str(int(ch) + 1) if ch != "9" else "8"
            return n[:i] + nouveau + n[i + 1:]
    i = next(i for i, ch in enumerate(n) if ch.isdigit())        # un zéro (« 0,0 ») : son premier chiffre devient 1
    return n[:i] + "1" + n[i + 1:]


def _muter_fort(n):
    """Le résultat imprimé ``n`` faussé de son premier chiffre significatif ±4 (1 → 5, 6 → 2) : un résultat d'un seul
    chiffre (« −6 mm² ») faussé de ±1 ne sort pas de son propre arrondi."""
    for i, ch in enumerate(n):
        if ch.isdigit() and ch != "0":
            d = int(ch)
            return n[:i] + str(d + 4 if d <= 5 else d - 4) + n[i + 1:]
    i = next(i for i, ch in enumerate(n) if ch.isdigit())
    return n[:i] + "5" + n[i + 1:]


# ======================================================================== les cas
def _gele(chemin, compute, cle="inp"):
    with open(chemin, encoding="utf-8") as fh:
        return [("gelé " + nom, compute(cas[cle])) for nom, cas in json.load(fh).items()]


def _bancs(moteur, banc):
    out = [("défaut", moteur.compute())]
    out += [(b["id"], moteur.compute(b["inp"], b.get("mat", MT.EXEMPLES))) for b in banc.BENCH]
    out += [(v["id"], moteur.compute(v["inp"], MT.EXEMPLES)) for v in banc.VALID]
    return out


def _corrige():
    with open("acier/reference/reference_double_corniere.json", encoding="utf-8") as fh:
        ref = json.load(fh)
    avant = MT.table_du_site
    MT.table_du_site = materiau_du_corrige(ref)
    try:
        return [("corrigé " + c["id"], M_DC.compute(c["inputs"])) for c in ref["cas"]]
    finally:
        MT.table_du_site = avant


# les CAS DE COUVERTURE : les branches que ni les bancs ni les cas gelés n'ouvrent (une vérification jamais active, un
# chemin du moteur jamais pris) — chacun dit ce qu'il doit ouvrir, et le §0 le contrôle
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import entrees as E_DCP  # noqa: E402
_LONG = dict(opt_blf="Oui", prof_S="IPE 600")
COUVERTURE = {
    "plat d'âme poutre–poutre": [
        ("assemblage long (βLf < 1)", M_PA, dict(_LONG, n1_u=7, p1_u=60, hp_u=440, prof_P="HEB 600", d_nt=0, l_n=0), "βLf"),
        ("plat long, section ABCD réduite", M_PA, dict(prof_S="IPE 400", d_nt=0, l_n=0, g_h=40, e2b_u=40, hp_u=290, n1_u=4,
                                                       p1_u=70, V_Ed=400, bp_u=140), "fort")],
    "plat d'âme sur poteau": [
        ("deux files, 2e file vérifiée", M_PAP, dict(d_nt=40, l_n=150, n2_u=2, p2_u=60, bp_u=160), "m2"),
        ("deux files, grugeage court", M_PAP, dict(d_nt=40, l_n=120, n2_u=2, p2_u=60, bp_u=160), "court"),
        ("plat long, ABCD réduite, assemblage long", M_PAP, dict(_LONG, g_h=40, e2b_u=40, n1_u=7, p1_u=60, hp_u=440, V_Ed=900,
                                                                 bp_u=140), "fort βLf")],
    "doubles cornières poutre–poutre": [
        ("deux files, grugeage court", M_DC, dict(n2S_u=2, p2_S=60, l_n=120, d_nt=50, corn_u="L150x90x10"), "court m2"),
        ("assemblage long (βLf < 1)", M_DC, dict(_LONG, n1S_u=7, p1S_u=60, n1P_u=7, p1P_u=60, LC_u=440, d_nt=0, l_n=0), "βLf")],
    "doubles cornières sur poteau": [
        ("deux files, 2e file vérifiée", M_DCP, dict(n2S_u=2, p2_S=60, d_nt=40, l_n=150, corn_u="L150x90x10"), "m2"),
        ("deux files, grugeage court", M_DCP, dict(n2S_u=2, p2_S=60, d_nt=40, l_n=120, corn_u="L150x90x10"), "court"),
        ("cornières soudées en chaînage", M_DCP, dict(fix_S=E_DCP.SOUDEE, fix_P=E_DCP.SOUDEE, nat_N=E_DCP.NAT_TYING, N_Ed=200),
         "wtS wtP"),
        ("assemblage long (βLf < 1)", M_DCP, dict(_LONG, n1S_u=7, p1S_u=60, n1P_u=7, p1P_u=60, LC_u=440), "βLf")],
}


def _ouvre(R, quoi):
    """Ce que le cas de couverture doit ouvrir est-il ouvert ?"""
    a = {c.key for c in R.checks if c.active}
    for q in quoi.split():
        if q == "βLf" and not min(R.get(k, 1) for k in ("bLf", "bLf_S", "bLf_P")) < 1:
            return False
        if q == "fort" and not (R.get("abcd") and R.abcd.fort and "abS" in a):
            return False
        if q == "court" and not R.get("court_N"):
            return False
        if q not in ("βLf", "fort", "court") and q not in a:
            return False
    return True


def _couverture(nom):
    out = []
    for titre, moteur, inp, quoi in COUVERTURE[nom]:
        R = moteur.compute(inp)
        chk(f"{nom} — couverture « {titre} » : ouvre {quoi}", _ouvre(R, quoi))
        out.append(("couverture " + titre, R))
    return out


VARIANTES = [
    ("plat d'âme poutre–poutre", DV_PA, lambda: _bancs(M_PA, B_PA) + _gele("tests/ref_plat_ame.json", M_PA.compute)),
    ("plat d'âme sur poteau", DV_PAP, lambda: _bancs(M_PAP, B_PAP) + _gele("tests/ref_fpc.json", M_PAP.compute)),
    ("doubles cornières poutre–poutre", DV_DC, lambda: (_bancs(M_DC, B_DC) + _corrige()
                                                        + _gele("tests/ref_doubles_cornieres.json", M_DC.compute))),
    ("doubles cornières sur poteau", DV_DCP, lambda: _bancs(M_DCP, B_DCP) + _gele("tests/ref_dcc.json", M_DCP.compute)),
]

# les vérifications dont la règle n'a pas de formule à remplacer (un critère : la gorge d'au moins 3 mm)
SANS_FORMULE = {"wa", "waS", "waP"}

BILAN = {}
ECHANTILLON = []        # (variante, cas, clé, Sub, Expression) — pour les mutations


def verifier_variante(nom, DV, cas):
    print(f"\n=== {nom} : {len(cas)} cas ===")
    n_dev = n_lignes = n_subs = 0
    cles = set()
    ecarts, vides, fins, incoherents, erreurs, sans_ou = [], [], [], [], [], []
    for nc, R in cas:
        for c in R.checks:
            if not c.active:
                continue
            cles.add(c.key)
            try:
                dev = DV.developpement(R, c)
            except Exception as e:                            # noqa: BLE001 — une erreur est un constat
                erreurs.append(f"{nc}/{c.key} : {type(e).__name__} {e}")
                continue
            n_dev += 1
            if not dev.ou.strip():
                sans_ou.append(f"{nc}/{c.key}")
            n_lignes += len(dev.lignes)
            f = dev.fin
            if not (f.ed.res == c.Ed and f.rd.res == c.Rd and (f.eta.res == c.eta or (math.isnan(f.eta.res)
                                                                                        and math.isnan(c.eta)))):
                fins.append(f"{nc}/{c.key}")
            subs = list(D.substitutions(dev))
            par_nom = {}
            for s in subs:
                if s.nom not in par_nom:
                    par_nom[s.nom] = s
            prouvees = 0
            for s in subs:
                if not mesurable(s):
                    continue
                g, m, r = D.colonnes(s)
                if not m:
                    continue
                try:
                    e = Expression(m)
                    v = e.valeur()
                    tol = tolerance(s, e)
                except Exception as ex:                       # noqa: BLE001
                    erreurs.append(f"{nc}/{c.key}/{s.nom} : « {m} » {type(ex).__name__} {ex}")
                    continue
                prouvees += 1
                if abs(v - s.res) > tol:
                    ecarts.append(f"{nc}/{c.key} : {g} {m} → {v:.6g} ≠ {s.res:.6g} (tol {tol:.3g})")
                else:
                    ECHANTILLON.append((nom, nc, c.key, s, e, tol))
                # cohérence : un symbole repris dans une substitution s'y imprime comme le résultat de sa propre ligne
                for ident, val in s.vals.items():
                    autre = par_nom.get(val[0])
                    if autre is None or autre is s or autre.nd == -1:
                        continue
                    imprime = D.resultat_a3(autre)[:-len(autre.unit) - 1] if autre.unit else D.resultat_a3(autre)
                    if FO_terme(val) != imprime:
                        incoherents.append(f"{nc}/{c.key} : {val[0]} = {FO_terme(val)} dans « {s.nom} », {imprime} sur sa ligne")
            n_subs += prouvees
            if prouvees <= 1 and c.key not in SANS_FORMULE:      # (la ligne du taux compte pour une)
                vides.append(f"{nc}/{c.key}")
    chk(f"{nom} : chaque vérification active a son développement, sans erreur ({n_dev})", not erreurs, "; ".join(erreurs[:4]))
    chk(f"{nom} : chaque développement a sa ligne « où / quoi »", not sans_ou, ", ".join(sans_ou[:6]))
    chk(f"{nom} : la dernière ligne porte Ed, Rd et η du moteur, à l'identique", not fins, ", ".join(fins[:6]))
    chk(f"{nom} : chaque vérification a au moins une substitution (hors critères sans formule)", not vides,
        ", ".join(vides[:8]))
    chk(f"{nom} : chaque valeur remplacée, évaluée, redonne le résultat du moteur ({n_subs} substitutions)",
        not ecarts, " | ".join(ecarts[:5]))
    chk(f"{nom} : un symbole porte la valeur de sa propre ligne", not incoherents, " | ".join(incoherents[:4]))
    BILAN[nom] = dict(cles=len(cles), developpements=n_dev, lignes=n_lignes, substitutions=n_subs)


def verifier_limites(nom, DV, cas):
    n, faux = 0, []
    for nc, R in cas:
        for L in DV.limites(R):
            g, m, r = D.colonnes(L.sub)
            e = Expression(m)
            n += 1
            if abs(e.valeur() - L.sub.res) > tolerance(L.sub, e):
                faux.append(f"{nc} : {L.piece} {g} {m} {r}")
            if not (L.piece and L.usage):
                faux.append(f"{nc} : limite sans pièce ou sans usage")
    chk(f"{nom} : chaque limite évaluée redonne la sienne ({n})", not faux, " | ".join(faux[:4]))


TOUS = {}
for nom, DV, charger in VARIANTES:
    cas = charger() + _couverture(nom)
    TOUS[nom] = cas
    verifier_variante(nom, DV, cas)
    verifier_limites(nom, DV, cas)
    toutes = {c.key for c in cas[0][1].checks}
    jamais = sorted(toutes - {c.key for _n, R in cas for c in R.checks if c.active})
    chk(f"{nom} : chaque vérification du moteur est développée au moins une fois ({len(toutes)})", not jamais, str(jamais))

print("\n=== 4. Évaluateur : il lit ce que le lecteur lit ===")
chk("« 0,6 × 800 × 245/1,25/10³ » = 94,08", abs(Expression("= 0,6 × 800 × 245/1,25/10³").valeur() - 94.08) < 1e-9)
chk("« √(41,67² + 56,82²) » et « min(1 ; 2,5) » et « |−3| » et « (4 − π) × 24² »",
    abs(Expression("√(41,67² + 56,82²)").valeur() - math.hypot(41.67, 56.82)) < 1e-9
    and Expression("min(1 ; 2,5)").valeur() == 1 and Expression("|−3|").valeur() == 3
    and abs(Expression("(4 − π) × 24²").valeur() - (4 - math.pi) * 576) < 1e-9)
chk("« 190 × 10 × 355/(1,27 × √3 × 1)/10³ » et « 6,25 × 10⁶/170² »",
    abs(Expression("190 × 10 × 355/(1,27 × √3 × 1)/10³").valeur() - 190 * 10 * 355 / (1.27 * math.sqrt(3)) / 1000) < 1e-9
    and abs(Expression("6,25 × 10⁶/170²").valeur() - 6.25e6 / 170 ** 2) < 1e-9)

print("\n=== 5. Mutations : une substitution faussée d'un chiffre rougit ===")
n_mut = n_vu = 0
silencieuses = []
nulles = 0
for nom, nc, cle, s, e, tol in ECHANTILLON:
    sens = e.sensibilites()
    if not s.res:                       # un résultat nul (rien ne charge la pièce : 0/1248) — son premier chiffre
        nulles += 1                     # faussé déplace le résultat d'un chiffre affiché au plus ; le §5 suivant le voit
        continue
    if not sens or max(sens) <= 0:
        continue
    i = max(range(len(sens)), key=lambda j: sens[j])
    x = list(e.x)
    x[i] = _valeur_imprimee(_muter(e.nombres[i]))
    n_mut += 1
    try:
        v = e.valeur(x)
        vu = abs(v - s.res) > tol
    except (ZeroDivisionError, ValueError, OverflowError):
        vu = True
    n_vu += vu
    if not vu:
        silencieuses.append(f"{nc}/{cle} : {D.colonnes(s)[1]} ({e.nombres[i]} → {_muter(e.nombres[i])})")
chk(f"chaque substitution faussée d'un chiffre (le premier du nombre le plus influent) rougit ({n_vu}/{n_mut}, "
    f"{nulles} résultats nuls à part)",
    n_mut > 1000 and not silencieuses, " | ".join(silencieuses[:5]))
n_res = 0
faux_res = []
for nom, nc, cle, s, e, tol in ECHANTILLON:
    r = D.colonnes(s)[2]
    m = re.search(r"[−-]?\d+(?:,\d+)?", r)
    if not m:
        continue
    faux = _valeur_imprimee(_muter_fort(m.group(0)).replace("−", "-"))
    if s.nd == -1:
        faux /= 100
    n_res += 1
    if abs(e.valeur() - faux) <= tol:
        faux_res.append(f"{nc}/{cle} : {r}")
chk(f"chaque résultat faussé de son premier chiffre (±4) rougit ({n_res})", n_res > 1000 and not faux_res, " | ".join(faux_res[:5]))
# un gabarit faussé, une valeur faussée : la preuve les voit
R0 = M_PA.compute()
c0 = R0.ck["bv"]
s0 = next(s for s in D.substitutions(DV_PA.developpement(R0, c0)) if s.nom == "Fv,Rd")
faux_gabarit = D.Sub(s0.nom, "av*fub*A/g/100", s0.vals, s0.res, s0.unit)
faux_val = D.Sub(s0.nom, s0.template, dict(s0.vals, A=("A", 254)), s0.res, s0.unit)
rouges = []
for s in (faux_gabarit, faux_val):
    e = Expression(D.colonnes(s)[1])
    rouges.append(abs(e.valeur() - s.res) > tolerance(s, e))
chk("un facteur d'unité oublié (/10² au lieu de /10³) et une aire faussée (254 au lieu de 245) rougissent", all(rouges),
    str(rouges))

print("\n=== 6. Ne rien changer : l'écran, l'API et la note A4 ne lisent pas le développement ===")
lecteurs = []
for racine in ("acier", "api_web", "modules", "site"):
    for d, _, fs in os.walk(racine):
        if "__pycache__" in d or os.sep + "moteur" in d.replace("site" + os.sep + "web" + os.sep + "moteur", os.sep + "moteur"):
            continue
        for f in fs:
            if not f.endswith(".py") or f in ("developpement.py", "developpement_briques.py") or f.startswith("note_a3"):
                continue
            p = os.path.join(d, f)
            with open(p, encoding="utf-8") as fh:
                if re.search(r"\bdeveloppement(_briques)?\b", fh.read()):
                    lecteurs.append(p)
chk("aucun fichier de l'écran, de l'API ou de la note A4 n'importe les développements (la note A3 seule les lira)",
    not lecteurs, ", ".join(lecteurs))

print("\n=== Bilan par variante ===")
for nom, b in BILAN.items():
    print(f"  {nom} : {b['cles']} vérifications différentes, {b['developpements']} développements, "
          f"{b['lignes']} lignes de calcul, {b['substitutions']} substitutions prouvées")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
