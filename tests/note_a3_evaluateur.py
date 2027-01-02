# -*- coding: utf-8 -*-
"""L'ÉVALUATEUR INDÉPENDANT des notes A3 du module acier — un outil de test PARTAGÉ (son nom ne commence pas par
« test_ » : ce n'est pas une suite, chaque module client l'appelle sur ses cas).

Le gabarit A3 (``acier/note_a3``) imprime, sous chaque formule, les VALEURS REMPLACÉES que le moteur du client écrit
(``developpement.colonnes(s)[1]``). Cet outil les relit comme un lecteur les lit — virgule décimale, ×, /, √, ², ³,
10³, 10⁶, |…|, π, min(… ; …) — et les ÉVALUE sans rien demander au moteur : chaque nombre imprimé devient une variable
(``en_python``), l'expression est compilée une fois (``Expression``), sa sensibilité à l'arrondi de chaque nombre est
mesurée (``tolerance`` : l'arrondi d'affichage). Une valeur remplacée qui ne redonne pas le résultat imprimé (et celui
du moteur) à l'arrondi près est une faute.

Ce qu'un client appelle (assemblages : tests/test_note_a3_substitutions.py ; les cornières, le choix de profilé et les
soudures au lot suivant) :

- ``verifier_developpements(nom, developper, cas, chk)`` : sur chaque cas ``(nom, R)``, chaque vérification active a
  son développement (« où / quoi », dernière ligne aux Ed, Rd et η du moteur à l'identique, au moins une substitution
  hors la ligne du taux et hors ``sans_formule`` — et hors un sollicitant INFINI : une épaisseur requise qu'aucune
  épaisseur ne satisfait n'a pas de nombre à remplacer), chaque valeur remplacée évaluée redonne le résultat, un
  symbole repris porte la valeur imprimée par sa propre ligne ;
- ``verifier_limites(nom, limites, cas, chk)`` : chaque limite évaluée redonne la sienne ;
- ``verifier_lignes(nom, lignes, chk)`` : de même, les lignes hors d'une vérification (un effort, une distance, un groupe) ;
- ``sans_ligne(imprime, donnees)`` : ce qu'un calcul reprend sans que la note l'ait écrit AVANT lui (``en_ordre(dev)`` : ce
  qu'un développement imprime, dans l'ordre) — « chaque calcul a sa ligne » (02/01/2027) ;
- ``lire(chk)`` : l'évaluateur lit ce que le lecteur lit (quelques écritures connues) ;
- ``mutations(echantillon, chk)`` : une substitution faussée d'un chiffre — le premier du nombre le plus influent —
  et un résultat faussé de son premier chiffre rougissent ; ``rougit(s)`` : la preuve d'une substitution donnée
  (un gabarit ou une valeur faussés exprès).

``chk(nom, condition, info)`` est le relevé de la suite qui appelle."""
import math
import re

from acier.substitution import terme
from acier.note_a3 import developpement as D

# (lot DH, étape 5, S3 point 10 — le harnais SUIT : les termes sans espace, « 1438 », s'écrivent « 1 438 ») les milliers à
# l'espace fine insécable, comme un lecteur les lit
_NOMBRE = re.compile(r"(?<![\w,.])(\d{1,3}(?:\u202f\d{3})+(?:,\d+)?|\d+(?:,\d+)?)")
_ENV = dict(sqrt=math.sqrt, min=min, max=max, abs=abs, pi=math.pi)


def en_python(texte):
    """« = 0,6 × 800 × 245/1,25/10³ » → « 0.6 * 800 * 245/1.25/(1000) » ; chaque nombre IMPRIMÉ devient une variable
    ``x0, x1…`` (rend l'expression et la liste des nombres)."""
    t = texte.strip()
    if t.startswith("= "):
        t = t[2:]
    t = re.sub(r"(?<![\d,])10³", "(K3)", t)
    t = re.sub(r"(?<![\d,])10⁶", "(K6)", t)
    # un facteur d'unités 10⁵, 10⁸ (le choix de profilé, NA4 3/7 : ``developpement.dix``) — 10² et 10⁴ se lisent
    # « 10 » au carré, à la quatrième (comme un diamètre de 10 mm au carré : leur lecture n'a pas changé)
    t = re.sub(r"(?<![\d,])10([⁵⁷⁸⁹])", lambda m: "(K" + str("⁰¹²³⁴⁵⁶⁷⁸⁹".index(m.group(1))) + ")", t)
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


def valeur_imprimee(s):
    return float(s.replace("\u202f", "").replace(",", "."))


def _delta(s):
    """Le demi-chiffre de l'impression d'un nombre : quatre chiffres significatifs (``substitution.decimales`` : un
    entier imprimé sans décimale a pu perdre les siennes au-delà de 1 000 ; en deçà, ses zéros ont été ôtés)."""
    x = valeur_imprimee(s)
    if x == 0:
        return 0.5e-4
    return 0.5 * 10 ** (-max(0, min(4, 3 - int(math.floor(math.log10(abs(x)))))))


class Expression:
    """Une colonne « valeurs remplacées », compilée une fois : sa valeur, et sa sensibilité à l'arrondi des nombres."""

    def __init__(self, texte):
        self.texte = texte
        self.py, self.nombres = en_python(texte)
        self.vars = ["x" + str(i) for i in range(len(self.nombres))]
        self.code = compile("lambda " + ", ".join(self.vars + ["K3=1000", "K6=1000000", "R3=3", "K5=10**5", "K7=10**7",
                                                              "K8=10**8", "K9=10**9"]) + ": " + self.py,
                            "<substitution>", "eval")
        self.f = eval(self.code, dict(_ENV, __builtins__={}))              # noqa: S307 — chaînes du moteur
        self.x = [valeur_imprimee(n) for n in self.nombres]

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
    (``taux.taux_vu``, la règle de l'écran du site : 100,02 % NON OK s'écrit 100,1 %)."""
    return 1.5 * sum(e.sensibilites()) + (1.5 if s.nd == -1 else 0.5) * unite_affichee(s) + 1e-9 * abs(s.res)


def mesurable(s):
    return s.template and s.res is not None and math.isfinite(s.res) and abs(s.res) < 1e8


def rougit(s):
    """La preuve voit-elle la substitution ``s`` fausse ? (sa valeur remplacée, évaluée, ne redonne pas ``s.res``)"""
    e = Expression(D.colonnes(s)[1])
    return abs(e.valeur() - s.res) > tolerance(s, e)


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


def verifier_developpements(nom, developper, cas, chk, sans_formule=frozenset(), echantillon=None):
    """Les développements de ``cas`` (``[(nom du cas, R)]``) par ``developper(R, c)`` : voir l'en-tête. Les
    substitutions prouvées vont dans ``echantillon`` (pour ``mutations``) ; rend le bilan (vérifications différentes,
    développements, lignes, substitutions prouvées)."""
    n_dev = n_lignes = n_subs = 0
    cles = set()
    ecarts, vides, fins, incoherents, erreurs, sans_ou = [], [], [], [], [], []
    for nc, R in cas:
        for c in R.checks:
            if not c.active:
                continue
            cles.add(c.key)
            try:
                dev = developper(R, c)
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
                elif echantillon is not None:
                    echantillon.append((nom, nc, c.key, s, e, tol))
                # cohérence : un symbole repris dans une substitution s'y imprime comme le résultat de sa propre ligne
                for _ident, val in s.vals.items():
                    autre = par_nom.get(val[0])
                    if autre is None or autre is s or autre.nd == -1:
                        continue
                    # (l'unité telle que l'A3 l'écrit : D.unite — « MPa » du moteur s'imprime « N/mm² », 13/12/2026)
                    un = D.unite(autre.unit)
                    imprime = D.resultat_a3(autre)[:-len(un) - 1] if un else D.resultat_a3(autre)
                    if terme(val).lstrip("−") != imprime.lstrip("−"):  # (son signe peut être passé dans la formule : D.signee)
                        incoherents.append(f"{nc}/{c.key} : {val[0]} = {terme(val)} dans « {s.nom} », {imprime} sur sa ligne")
            n_subs += prouvees
            # au moins une substitution HORS la ligne du taux — qui n'en est une que si la résistance est positive (une
            # résistance nulle n'a pas de division à écrire : ``developpement.fin``)
            taux_prouve = 1 if (mesurable(f.eta) and D.colonnes(f.eta)[1]) else 0
            if prouvees - taux_prouve < 1 and c.key not in sans_formule and math.isfinite(c.Ed):
                vides.append(f"{nc}/{c.key}")
    chk(f"{nom} : chaque vérification active a son développement, sans erreur ({n_dev})", not erreurs, "; ".join(erreurs[:4]))
    chk(f"{nom} : chaque développement a sa ligne « où / quoi »", not sans_ou, ", ".join(sans_ou[:6]))
    chk(f"{nom} : la dernière ligne porte Ed, Rd et η du moteur, à l'identique", not fins, ", ".join(fins[:6]))
    chk(f"{nom} : chaque vérification a au moins une substitution (hors critères sans formule)", not vides,
        ", ".join(vides[:8]))
    chk(f"{nom} : chaque valeur remplacée, évaluée, redonne le résultat du moteur ({n_subs} substitutions)",
        not ecarts, " | ".join(ecarts[:5]))
    chk(f"{nom} : un symbole porte la valeur de sa propre ligne", not incoherents, " | ".join(incoherents[:4]))
    return dict(cles=len(cles), developpements=n_dev, lignes=n_lignes, substitutions=n_subs)


# ----------------------------------------------------------------- les TABLEAUX DE CALCUL (NA5, 13/12/2026)
_DONNEE = re.compile(r"^\s*(\S+) = (.+?)\s*$")


def valeurs_imprimees(textes):
    """Les grandeurs qu'un lecteur lit autour d'un tableau : ``{symbole: texte}`` depuis des textes « R = 35 kN ·
    b = L = 300 mm », « X′ = 85 mm · Y′ = 90 mm (§ 2) » ou des lignes de calcul (« H = R·(X′ − uV)/bras », « = 30,14 kN
    ») ; le texte d'une grandeur nommée par une autre (« N = R », « V = H », « N = −R ») est celui de sa source."""
    out = {}
    for t in textes:
        t = re.sub(r"\s*\(§ ?\d+\)", "", t)
        for morceau in re.split(r" · | ; ", t):
            m = _DONNEE.match(morceau)
            if not m:
                continue
            sym, reste = m.group(1), m.group(2).split(" = ")[-1]
            out[sym] = reste.split(" ")[0]
    for sym, v in list(out.items()):                     # une source nommée : « N = R », « N = −R »
        signe = "−" if v.startswith("−") else ""
        src = v.lstrip("−")
        if src in out and src != sym and not re.match(r"^[\d,]+$", src):
            out[sym] = (signe + out[src]).replace("−−", "")
    return out


def _meme_nombre(a, b):
    """Deux écritures du même nombre (« 355,0 » au chapitre des limites, « 355 » dans une formule)."""
    try:
        return valeur_imprimee(a.replace("−", "-")) == valeur_imprimee(b.replace("−", "-"))
    except ValueError:
        return a == b


def arrondi_de(a, x):
    """(NA5 4/4) « a » est-il le nombre ``x`` à sa dernière décimale imprimée, au demi près ? Le même calcul fait par
    deux chemins du moteur diffère au bruit de la virgule flottante : M = 35 × 87,5/10³ vaut 3,0625 pour une coupe et
    3,0624999… pour une autre, imprimés « 3,063 » et « 3,062 » — la ligne écrite une fois au-dessus du tableau vaut
    pour les deux (la tolérance d'un demi-chiffre, pas plus : un autre nombre reste une faute)."""
    try:
        v = valeur_imprimee(a.replace("−", "-"))
    except ValueError:
        return False
    dec = len(a.split(",")[1]) if "," in a else 0
    return abs(v - x) <= 0.5 * 10 ** -dec + 1e-9 * max(1.0, abs(x))


def verifier_tableaux(nom, tableaux, chk, moteur=None, echantillon=None):
    """Chaque case de chaque tableau de calcul se refait à la calculette depuis la FORMULE de son en-tête et les
    valeurs de SA ligne (ou celles imprimées autour du tableau) — ``tableaux`` : ``[(étiquette, en-têtes, lignes,
    autour)]`` où ``en-têtes`` = ``[(symbole, formule imprimée)]``, ``lignes`` = ``[(étiquette, {symbole: texte de la
    case}, {symbole: Sub})]`` et ``autour`` = ``{symbole: texte}`` (``valeurs_imprimees``). Preuves : (1) la formule de
    l'en-tête est celle de chaque case de sa colonne ; (2) chaque case imprime le résultat de sa substitution ; (3)
    chaque terme de la formule est imprimé dans la ligne ou autour, au même nombre (« 355,0 » des limites vaut « 355 ») ; (4) la formule, évaluée avec ces
    nombres, redonne la case (l'arrondi d'affichage) ; (5) ``moteur(étiquette, ligne, symbole)`` — la valeur du moteur
    quand la case en est une — à l'identique. Rend le nombre de cases prouvées."""
    n, fautes = 0, {k: [] for k in ("en-tête", "case", "terme", "valeur", "moteur", "erreur")}
    for tag, entetes, lignes, autour in tableaux:
        formules = dict(entetes)
        for etiq, cases, subs in lignes:
            for sym, s in subs.items():
                imprime = cases.get(sym)
                try:
                    r = D.resultat_a3(s)
                    un = D.unite(s.unit or "")
                    attendu = r[:-len(un) - 1] if un and r.endswith(" " + un) else r
                    if imprime != attendu:
                        fautes["case"].append(f"{tag} · {etiq} · {sym} : « {imprime} » au lieu de « {attendu} »")
                    if not s.template:
                        continue
                    g, m, _r = D.colonnes(s)
                    if g.partition(" = ")[2] != formules.get(sym):
                        fautes["en-tête"].append(f"{tag} · {etiq} · {sym} : en-tête « {formules.get(sym)} », formule « {g} »")
                    for val in s.vals.values():
                        vu = cases.get(val[0], autour.get(val[0]))
                        if vu is None or not (_meme_nombre(vu, terme(val)) or (isinstance(val[1], (int, float)) and arrondi_de(vu, val[1]))):
                            fautes["terme"].append(f"{tag} · {etiq} · {sym} : {val[0]} = {terme(val)} lu « {vu} »")
                    e = Expression(m)
                    tol = tolerance(s, e)
                    if abs(e.valeur() - s.res) > tol or abs(e.valeur() - valeur_imprimee(attendu.replace("−", "-").rstrip(" %")) / (100 if s.nd == -1 else 1)) > tol + unite_affichee(s):
                        fautes["valeur"].append(f"{tag} · {etiq} · {sym} : {m} → {e.valeur():.6g} ≠ {s.res:.6g}")
                    elif echantillon is not None:
                        echantillon.append((nom, tag, sym, s, e, tol))
                    n += 1
                except Exception as ex:                     # noqa: BLE001 — une erreur est un constat
                    fautes["erreur"].append(f"{tag} · {etiq} · {sym} : {type(ex).__name__} {ex}")
                if moteur is not None:
                    ref = moteur(tag, etiq, sym)
                    if ref is not None and abs(abs(s.res) - abs(ref)) > 1e-9 * max(1.0, abs(ref)):
                        fautes["moteur"].append(f"{tag} · {etiq} · {sym} : {s.res!r} ≠ moteur {ref!r}")
    chk(f"{nom} : chaque en-tête de tableau porte la formule de chaque case de sa colonne", not fautes["en-tête"],
        fautes["en-tête"][:3])
    chk(f"{nom} : chaque case imprime le résultat de sa formule, au chiffre près", not fautes["case"], fautes["case"][:3])
    chk(f"{nom} : chaque terme de chaque formule est imprimé dans la ligne ou autour du tableau, au même chiffre",
        not fautes["terme"], fautes["terme"][:3])
    chk(f"{nom} : chaque case se refait à la calculette depuis son en-tête et les valeurs de sa ligne ({n} cases)",
        not fautes["valeur"] and not fautes["erreur"] and n > 0, (fautes["valeur"] + fautes["erreur"])[:3])
    if moteur is not None:
        chk(f"{nom} : chaque case qui est une grandeur du moteur la porte à l'identique", not fautes["moteur"],
            fautes["moteur"][:3])
    return n


# ------------------------------------------------------------ chaque calcul a sa ligne, imprimée avant lui (02/01/2027)
def en_ordre(dev):
    """Ce qu'un développement imprime, dans l'ordre : ses lignes de calcul (les cases d'un tableau de directions comprises),
    ses phrases, sa dernière ligne."""
    for x in dev.lignes:
        yield from ([c for _sym, *cases in x.lignes for c in cases if c is not None] if isinstance(x, D.Directions) else [x])
    yield from (dev.fin.ed, dev.fin.rd, dev.fin.eta)


def _nu(sym):
    """Le nom seul : « |My| », « −kb », « Fb,hor,Rd (plat) »."""
    return sym.strip("|−").replace("_", "").split(" (")[0]


def _tableau_dit(t):
    """Ce qu'un tableau dit : ses titres (« x = −200 »), « T = 26,73 » (le nom de la colonne, ou du coin d'une matrice), « T1 = 26,73 »
    à la ligne 1, « ΣT = 28,88 » au bout de la sienne."""
    noms = [_nu(e) for e in t.entetes]
    return [*t.entetes] + [q for L in t.lignes for q in (L[0], f"{L[0]} = {L[-1]}", *(f"{noms[0]} = {c}" for c in L[1:]), *(
        f"{n}{k} = {c}" for n, c in zip(noms, L) for k in ("", L[0])))]


def _dit(nom, v, textes):
    """Un texte dit-il « nom = v », à sa dernière décimale et au signe près, même au bout d'une égalité (« Npl,Rd = Nc,Rd = 1 835 kN ») ?"""
    lu = re.compile(rf"(?<![\w,·]){re.escape(nom)}(?: = [^ ;·]+)* = ([−-]?)(\d[\d\u202f]*(?:,\d+)?|∞)")
    return any(arrondi_de(m.group(2), abs(v)) if isinstance(v, (int, float)) and math.isfinite(v) else m.group(2) == terme(("", v))
               for t in textes for m in lu.finditer(t))


def sans_ligne(imprime, donnees=()):
    """Les valeurs qu'un calcul reprend sans que rien, AVANT lui, ne les écrive : ``imprime``, ce que la note imprime dans l'ordre (une
    ligne de calcul, une phrase, un tableau, un couple (nom, valeur) déjà écrit) ; ``donnees``, les noms des données. Une valeur est
    écrite par la ligne qui porte son nom, par le taux d'une vérification (« ηM ») ou par une phrase qui la nomme. Rend
    [(la ligne, le nom, la valeur)]."""
    ecrits, textes, out = {}, [], []
    for x in imprime:
        if isinstance(x, D.Sub):
            for sym, v, *_ in x.vals.values() if x.template else ():
                n = _nu(sym)
                if n not in donnees and not any(a == v or isinstance(v, (int, float)) and isinstance(a, (int, float)) and math.isclose(
                        abs(a), abs(v), rel_tol=1e-9, abs_tol=1e-9) for k in {n, "η" if n[:1] == "η" else n} for a in ecrits.get(k, ())) \
                        and not _dit(n, v, textes):
                    out.append((x.nom, n, v))
            x = x.nom, x.res
        if isinstance(x, tuple):
            ecrits.setdefault(_nu(x[0]), []).append(x[1])
        else:
            textes += _tableau_dit(x) if hasattr(x, "entetes") else [x if isinstance(x, str) else getattr(x, "texte", "")]
    return out


def verifier_lignes(nom, lignes, chk, echantillon=None):
    """Des lignes de calcul hors d'une vérification (un effort, une distance, un groupe, la flexion d'un joint) : ``lignes``, [(cas, lieu,
    ligne)] ; chaque valeur remplacée, évaluée, redonne le résultat. Les lignes prouvées vont dans ``echantillon`` (pour ``mutations`` ; un
    résultat nul n'y montrerait pas un premier chiffre faussé)."""
    n, faux = 0, []
    for nc, lieu, s in lignes:
        g, m, r = D.colonnes(s) if isinstance(s, D.Sub) and s.template and mesurable(s) else ("", "", "")
        if not m:
            continue
        e = Expression(m)
        tol = tolerance(s, e)
        n += 1
        if abs(e.valeur() - s.res) > tol:
            faux.append(f"{nc}/{lieu} : {g} {m} {r}")
        elif s.res != 0 and echantillon is not None:
            echantillon.append((nom, nc, lieu, s, e, tol))
    chk(f"{nom} : chaque valeur remplacée des chapitres sans verdict, évaluée, redonne le résultat du moteur ({n} substitutions)", not faux, faux[:4])
    return n


def verifier_limites(nom, limites, cas, chk):
    """Chaque limite de ``limites(R)`` (des ``developpement.Limite``), évaluée, redonne la sienne ; chacune a sa pièce et
    son usage."""
    n, faux = 0, []
    for nc, R in cas:
        for L in limites(R):
            g, m, r = D.colonnes(L.sub)
            e = Expression(m)
            n += 1
            if abs(e.valeur() - L.sub.res) > tolerance(L.sub, e):
                faux.append(f"{nc} : {L.piece} {g} {m} {r}")
            if not (L.piece and L.usage):
                faux.append(f"{nc} : limite sans pièce ou sans usage")
    chk(f"{nom} : chaque limite évaluée redonne la sienne ({n})", not faux, " | ".join(faux[:4]))
    return n


def lire(chk):
    """L'évaluateur lit ce que le lecteur lit."""
    chk("« 0,6 × 800 × 245/1,25/10³ » = 94,08", abs(Expression("= 0,6 × 800 × 245/1,25/10³").valeur() - 94.08) < 1e-9)
    chk("« √(41,67² + 56,82²) » et « min(1 ; 2,5) » et « |−3| » et « (4 − π) × 24² »",
        abs(Expression("√(41,67² + 56,82²)").valeur() - math.hypot(41.67, 56.82)) < 1e-9
        and Expression("min(1 ; 2,5)").valeur() == 1 and Expression("|−3|").valeur() == 3
        and abs(Expression("(4 − π) × 24²").valeur() - (4 - math.pi) * 576) < 1e-9)
    chk("« 190 × 10 × 355/(1,27 × √3 × 1)/10³ » et « 6,25 × 10⁶/170² »",
        abs(Expression("190 × 10 × 355/(1,27 × √3 × 1)/10³").valeur() - 190 * 10 * 355 / (1.27 * math.sqrt(3)) / 1000) < 1e-9
        and abs(Expression("6,25 × 10⁶/170²").valeur() - 6.25e6 / 170 ** 2) < 1e-9)
    chk("les milliers à l'espace fine : « 1 437,9 × 210 000/(3 × 1 100³) » = 1437,9 × 210000/(3 × 1100³), trois nombres et un facteur",
        abs(Expression("1\u202f437,9 × 210\u202f000/(3 × 1\u202f100³)").valeur() - 1437.9 * 210000 / (3 * 1100 ** 3)) < 1e-12
        and Expression("1\u202f437,9 × 210\u202f000/(3 × 1\u202f100³)").nombres == ["1\u202f437,9", "210\u202f000", "3", "1\u202f100"])


def mutations(echantillon, chk, minimum=1000):
    """Une substitution faussée d'un chiffre (le premier du nombre le plus influent) rougit ; un résultat faussé de
    son premier chiffre (±4) rougit — sur l'``echantillon`` de ``verifier_developpements``."""
    n_mut = n_vu = nulles = 0
    silencieuses = []
    for _nom, nc, cle, s, e, tol in echantillon:
        sens = e.sensibilites()
        if not s.res:                   # un résultat nul (rien ne charge la pièce : 0/1248) — son premier chiffre
            nulles += 1                 # faussé déplace le résultat d'un chiffre affiché au plus ; le suivant le voit
            continue
        if not sens or max(sens) <= 0:
            continue
        i = max(range(len(sens)), key=lambda j: sens[j])
        x = list(e.x)
        x[i] = valeur_imprimee(_muter(e.nombres[i]))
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
        f"{nulles} résultats nuls à part)", n_mut > minimum and not silencieuses, " | ".join(silencieuses[:5]))
    n_res = 0
    faux_res = []
    for _nom, nc, cle, s, e, tol in echantillon:
        r = D.colonnes(s)[2]
        m = re.search(r"[−-]?\d+(?:,\d+)?", r)
        if not m:
            continue
        faux = valeur_imprimee(_muter_fort(m.group(0)).replace("−", "-"))
        if s.nd == -1:
            faux /= 100
        n_res += 1
        if abs(e.valeur() - faux) <= tol:
            faux_res.append(f"{nc}/{cle} : {r}")
    chk(f"chaque résultat faussé de son premier chiffre (±4) rougit ({n_res})", n_res > minimum and not faux_res,
        " | ".join(faux_res[:5]))
