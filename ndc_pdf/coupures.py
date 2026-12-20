# -*- coding: utf-8 -*-
r"""coupures.py — LA règle « où une ligne peut finir » des notes de calcul, écrite UNE fois (lot DH, étape 3 :
corrections K3.1 et K3.3 du plan ; décisions D1 à D9 du chef de lot du 17/12/2026).

Défaut d'origine (le propriétaire, 15/12/2026) : une valeur coupée en fin de ligne, « Mj,Rd = » puis « 241,3 kNm » sur
la ligne suivante. La même erreur dans toutes les notes : « Fz = » / « 25,00 kN », « 73,2 » / « cm », « selon EN » /
« 1993-1-8 », « § » / « 29) », « = 2 » / « 560,0 kN »… Chaque repli du kit coupait à la dernière espace qui tenait.

QUI L'APPELLE : chaque repli du kit des notes — ``kit.Doc.wrap`` (le texte courant ; notes A3, note A4 des
assemblages, plancher, Prix des grues, démonstration du kit…), ``riche.envelopper`` (le texte riche : béton, bois,
garde-corps, SAF, sections ; les cases riches de ``kit.table``), ``acier/note_a3/tableau_calcul._couper`` (la formule
repliée d'un en-tête de tableau A3). Les substitutions de ``riche.formule_calee`` gardent leur méthode, des lignes de
suite qui commencent par « = » (D2).

ELLE LIT LA FORME — la typographie française de l'espace insécable —, et une seule liste fermée, assumée : les mots qui
désignent un numéro (``DESIGNATIONS``).

ON NE COUPE JAMAIS, à une espace ordinaire :
 1. après « = » quand une VALEUR suit : un nombre, signé ou non, qui n'ouvre pas une formule — ou une valeur écrite par
    son CALCUL, une expression NUMÉRIQUE (des nombres et des opérateurs, AUCUN symbole : « npl = 400/(989,8/1) » de la
    note sans les taux, « = 0,9 × 360/1,25 »), ou un vecteur (« e = (−0,9996 ; 0,0287 ; 0) ») — constat de relecture
    du 18/12/2026 : la note sans les taux écrit un rapport repris par son quotient (K2.5), et « npl = » finissait de
    nouveau la ligne, la valeur sur la suivante (le défaut (3) du propriétaire) ;
    (R11, lot DH, étape 4 — décision du chef de lot du 19/12/2026, reliquat 47) une CHAÎNE d'égalités qui finit par une
    valeur se tient comme une valeur : après « = », « symbole = valeur » (« My,R = » ⏎ « Mz = 0 kNm » de la note des
    soudures, la forme du défaut (3) du propriétaire) — la coupure se fait avant le premier membre de la chaîne ; un
    symbole est un mot qui porte une lettre et aucun opérateur (« Mz », « My,R », « T ») : une formule (« Fv,Ed/Fv,Rd »)
    n'en est pas un ;
 2. après une relation (≤ ≥ < > ≈ ≠ →) : elle ne finit jamais une ligne, elle ouvre la suivante (D3) ;
 3. avant « = » : le symbole reste avec son égalité (texte courant et cases ; pas les substitutions, D2) ;
 4. entre un nombre et le mot qui le suit, unité ou chose comptée (« 450 mm », « 100 kg/(mm·cm) », « 3 tronçons ») ;
 5. entre une désignation et son numéro (« EN 1993-1-8 », « § 29 », « L 120x120x15 », « M20 8.8 », « NBN B 51-001 »,
    « figure C.1 », « annexe B ») ; un sigle élidé reste un sigle (« l'EN 1168 ») ;
 6. dans le trait d'union d'une référence (« 1993- » / « 1-8 ») ;
 7. avant « ; », « : », « ? », « ! », « » », « , », « ) » ou « ] » ;
 8. après « ( », « [ » ou « « » ;
 9. avant « · » posé entre deux espaces : un séparateur, comme « ; » (D4) ;
10. entre un nombre de 1 à 3 chiffres et un groupe de 3 chiffres qui le suit : « 2 » / « 560,0 kN » se lit 2 puis
    560 (D9) ;
11. entre un signe seul et son nombre (« − » / « 1,50 ») ;
12. selon la FONCTION de repli (D1 ; K3.3, la place de ×, + et −) : ``FIN`` — ``Doc.wrap`` et les tableaux A3 — le
    signe finit la ligne, on ne coupe jamais AVANT lui ; ``TETE`` — ``riche.envelopper`` — il ouvre la ligne suivante,
    on ne coupe jamais APRÈS lui.
Toute autre coupure est permise (D4) : entre deux mots, après « , ; : », après « · » ou « / » posés entre deux
espaces, après « = » devant une formule (une expression qui porte un symbole : « k = » / « 3·E·I·L/(a²·(L − a)²) »,
« = » / « 2 × fy »), devant une relation, dans une courte parenthèse (« (n1 − » / « 1)·p1 »).

LE REPLI DE SECOURS (D5), un seul : un GROUPE (des mots qu'aucune coupure permise ne sépare) plus large que la ligne se
coupe devant un « = », sinon à la dernière espace ordinaire qui tient, sinon, en dernier recours, à une espace
insécable posée à la main (celle où la règle couperait, de préférence) ; jamais dans un mot.
LE DERNIER CRAN (décision R3 du chef de lot, 18/12/2026 : une note ne doit JAMAIS être refusée parce qu'une formule ne
tient pas dans sa colonne) : une FORMULE d'un seul tenant, sans espace, plus large que sa ligne (« 0,5·aLT·λ̄0²·My,Ed/
(χLT·Mpl,y,Rd)·Mz,Ed/Mpl,z,Rd » d'un poteau en flexion déviée) se coupe après un signe de produit (« · », « × ») du
niveau de parenthèses le plus bas, puis, à défaut, après « / » — le niveau suivant seulement quand aucun signe du niveau
plus bas ne laisse une tête qui tient ; jamais dans un nom (« Mpl,y,Rd », « χLT » n'ont pas de signe : ils restent
entiers) ; le signe finit la ligne (``FIN`` : ``Doc.wrap``, les tableaux A3 — D1 ; ``TETE`` : il ouvre la suivante). Les
deux morceaux restent COLLÉS (aucune espace ne s'ajoute entre eux s'ils se retrouvent sur une même ligne). Une ligne qui
tient ne passe jamais par ce cran : elle ne change pas. Un mot sans signe plus large que sa ligne reste entier (il
dépasse, comme avant : la mise en page qui le pose le relève).

Bibliothèque standard seule (le paquet des notes, ``note.zip``, la porte au navigateur avec le reste de ``ndc_pdf``).
"""
import re

MOTIF_CHAINE = "après « = » devant une chaîne d'égalités qui finit par une valeur (R11)"
FIN, TETE = "fin", "tête"                 # la place de × + − : le signe FINIT la ligne / il ouvre (la TÊTE de) la suivante

RELATIONS = frozenset("≤≥<>≈≠→")
SIGNES = frozenset(("×", "+", "−", "-"))  # « - » : le trait d'union tapé pour un moins, seul entre deux espaces
_UNAIRES = frozenset(("−", "-", "+", "±"))
_OPERATEURS_APRES = frozenset(("×", "/", "+", "−", "-", "*", "^"))
_OPS_DANS = frozenset("×·/+−*^=")
INSECABLES = "\u00a0\u202f"               # les espaces insécables posées à la main (U+00A0, U+202F fine) : elles lient
_LIANTS = "\u00a0\u202f\u2009\u2060"      # (dans un nombre : les groupes de chiffres)
PRODUITS, DIVISION = "·×", "/"             # (R3) les signes où le dernier cran du repli de secours coupe une formule

# la liste FERMÉE des mots qui désignent un numéro (la règle 5, avec les sigles en capitales) : comparés en minuscules
DESIGNATIONS = frozenset(("§", "ø", "n°", "tab.", "tableau", "figure", "fig.", "annexe", "art.", "eurocode", "classe"))

_NUM = r"[(\[]?[−\-+±]?\d+(?:[" + _LIANTS + r"]\d{3})*(?:[,.]\d+)?"
_NOMBRE = re.compile("^" + _NUM + "$")
# une VALEUR : un nombre, suivi au plus de « % » ou de son unité liée par une insécable (« 3,00 m », « 85 % »)
_VALEUR = re.compile("^(" + _NUM + r")(?:%|[" + INSECABLES + r"](?:[^\W\d_]|[µ°%‰]).*)?$")
_DEBUT_NOMBRE = re.compile(r"^[−\-+±]?\d")
_SIGLE = re.compile(r"^(?:[A-Z]{1,6}|§+)$")
_ELISION = re.compile(r"^[lLdD][’']")
_BOULON = re.compile(r"^M\d{1,2}$")
_CLASSE = re.compile(r"^\d{1,2}\.\d")
_NUMERO_CAPITALE = re.compile(r"^[A-Z]\.?\d")                 # « C.1 », « A2 »
_LETTRE_SEULE = re.compile(r"^[A-Z][,;:.)\]]*$")              # « B », « B, » (annexe B)
_PETIT_NOMBRE = re.compile(r"^[(\[]?[−\-+±]?\d{1,3}$")
_GROUPE_3 = re.compile(r"^\d{3}(?!\d)")
_TRAIT_REF = re.compile(r"\w-$")
_PONCT_FIN = ",;:.)]»"


# ------------------------------------------------------------------ les formes
def est_nombre(t):
    """Un nombre écrit seul : « 25,00 », « −1,5 », « 1 234,5 » (groupes liés par une insécable), « (12 »."""
    return bool(_NOMBRE.match(t))


def est_valeur(mots, k):
    """``mots[k:]`` commence-t-il par une VALEUR : un nombre (suivi au plus d'une ponctuation, de « % » ou de son unité
    liée par une insécable : « 3,00 m ») qui n'ouvre pas une formule (le mot suivant n'est pas un opérateur) — ou un
    signe seul suivi d'une telle valeur (« − 1,50 ») ?"""
    if k >= len(mots):
        return False
    t = mots[k]
    if t in _UNAIRES and k + 1 < len(mots) and _DEBUT_NOMBRE.match(mots[k + 1]):
        return est_valeur(mots, k + 1)
    if not _DEBUT_NOMBRE.match(t):
        return False
    m = _VALEUR.match(t.rstrip(_PONCT_FIN))
    if m is None or any(c in _OPS_DANS for c in m.group(1)[1:]):
        return False
    # (« · » posé entre deux espaces est un séparateur, comme une virgule : « wz = 1,31 · npl = 0,4041 »)
    return not (k + 1 < len(mots) and mots[k + 1] in _OPERATEURS_APRES)


def mot_numerique(t):
    """Un mot d'une expression NUMÉRIQUE : au moins un chiffre, aucune lettre — des chiffres, des séparateurs, des
    opérateurs, des parenthèses, des exposants (« 400/(989,8/1) », « (−0,9996 », « 10³/(453,4 », « |50,13|/160,4 »)."""
    return any(c.isdigit() for c in t) and not any(c.isalpha() for c in t)


def est_expression_numerique(mots, k):
    """``mots[k:]`` commence-t-il par une expression NUMÉRIQUE — une valeur écrite par son calcul (« 400/(989,8/1) »,
    « 0,9 × 360/1,25 », « (3,2 + 1,1)/9,8 ») ou un vecteur (« (−0,9996 ; 0,0287 ; 0) ») : un premier mot numérique
    (``mot_numerique``), puis, tant qu'un opérateur posé entre deux espaces le suit, un mot numérique après chaque
    opérateur ? Un symbole dans l'expression (« 2 × fy ») en fait une FORMULE : couper après « = » y reste permis."""
    if k >= len(mots) or not mot_numerique(mots[k]):
        return False
    j = k
    while j + 1 < len(mots) and mots[j + 1] in _OPERATEURS_APRES:
        if j + 2 >= len(mots) or not mot_numerique(mots[j + 2]):
            return False
        j += 2
    return True


_OPERATEURS_SYMBOLE = frozenset("×·/+−*^()[]=<>≤≥≈≠→;:")


def est_symbole(t):
    """(R11) Un SYMBOLE écrit seul : un mot qui porte une lettre et aucun opérateur ni parenthèse (« Mz », « My,R », « T »,
    « Fv,Ed ») — une formule (« Fv,Ed/Fv,Rd », « 3·E·I ») n'en est pas un."""
    return bool(t) and any(c.isalpha() for c in t) and not any(c in _OPERATEURS_SYMBOLE for c in t)


def est_chaine_valeur(mots, k):
    """(R11) ``mots[k:]`` commence-t-il par une CHAÎNE d'égalités qui finit par une valeur — un symbole, « = », puis une
    valeur (``est_valeur``), une valeur écrite par son calcul (``est_expression_numerique``) ou une autre chaîne :
    « Mz = 0 kNm », « Mz,R = T = 0 kNm » ?"""
    if k + 2 >= len(mots) or mots[k + 1] != "=" or not est_symbole(mots[k]):
        return False
    return est_valeur(mots, k + 2) or est_expression_numerique(mots, k + 2) or est_chaine_valeur(mots, k + 2)


def est_mot(t):
    """Un MOT (une unité, une chose comptée) : il commence par une lettre, µ, °, % ou ‰."""
    return bool(t) and (t[0].isalpha() or t[0] in "µ°%‰")


def _egal_en_fin(t):
    """« = », ou un « = » collé à son symbole (« Fz= »)."""
    return t == "=" or (t.endswith("=") and any(c.isalpha() for c in t))


def _designation(t):
    """Le mot ``t`` désigne-t-il un numéro (la règle 5) : un sigle en capitales (élidé ou non : « l'EN »), « § », un mot de
    la liste fermée ; rend « sigle », « mot » ou None."""
    if _ELISION.match(t) and len(t) > 2:
        t = t[2:]
    if _SIGLE.match(t):
        return "sigle"
    if t.lower() in DESIGNATIONS or (t[:1].lower() + t[1:]) in DESIGNATIONS:
        return "mot"
    return None


def _numero(mots, k, sorte):
    """``mots[k]`` ouvre-t-il le NUMÉRO d'une désignation (de sorte « sigle » ou « mot ») : un chiffre ; une capitale
    suivie d'un chiffre (« C.1 ») ; une capitale seule suivie d'un nombre (« B 51-001 ») — ou, après un mot de la liste
    fermée, une capitale seule (« annexe B ») ?"""
    t = mots[k]
    if t[:1].isdigit() or _NUMERO_CAPITALE.match(t):
        return True
    if _LETTRE_SEULE.match(t):
        return sorte == "mot" or (k + 1 < len(mots) and mots[k + 1][:1].isdigit())
    return False


# ------------------------------------------------------------------ une coupure
def motif(mots, i, convention=FIN):
    """Pourquoi la coupure entre ``mots[i]`` et ``mots[i + 1]`` (deux mots séparés par une espace ordinaire, tels que
    l'œil les lit) est INTERDITE — la règle, en clair — ; None : elle est permise. ``convention`` : la fonction de repli
    qui coupe (``FIN`` : ``Doc.wrap``, les tableaux A3 ; ``TETE`` : ``riche.envelopper``)."""
    a, b = mots[i], mots[i + 1]
    if _egal_en_fin(a) and (est_valeur(mots, i + 1) or est_expression_numerique(mots, i + 1)):
        return "après « = » devant une valeur"
    if _egal_en_fin(a) and est_chaine_valeur(mots, i + 1):
        return MOTIF_CHAINE
    if a[-1:] in RELATIONS:
        return "après une relation (elle ouvre la ligne suivante)"
    if b[:1] == "=":
        return "avant « = »"
    if est_nombre(a) and est_mot(b):
        return "entre un nombre et son mot"
    sorte = _designation(a)
    if (sorte and _numero(mots, i + 1, sorte)) or (_BOULON.match(a) and _CLASSE.match(b)):
        return "entre une désignation et son numéro"
    if _TRAIT_REF.search(a) and b[:1].isdigit():
        return "dans le trait d'union d'une référence"
    if b[:1] in ";:?!»,)]":
        return "avant une ponctuation haute ou une fermante"
    if a[-1:] in "([«":
        return "après une ouvrante"
    if b == "·":
        return "avant « · » séparateur"
    if _PETIT_NOMBRE.match(a) and _GROUPE_3.match(b):
        return "dans les milliers d'un nombre"
    if a in _UNAIRES and b[:1].isdigit() and (i == 0 or _egal_en_fin(mots[i - 1]) or mots[i - 1][-1:] in RELATIONS
                                              or mots[i - 1][-1:] in "([«" or mots[i - 1] in SIGNES):
        return "entre un signe et son nombre"
    if convention == FIN and b in SIGNES:
        return "avant × + − (le signe finit la ligne)"
    if convention == TETE and a in SIGNES:
        return "après × + − (le signe ouvre la ligne suivante)"
    return None


def permise(mots, i, convention=FIN):
    return motif(mots, i, convention) is None


def lisible(t):
    """Le texte d'un segment composé du texte riche (mini-LaTeX de ``mathx``) tel que l'œil le lit, pour la règle :
    « f_{max} » → « fmax », « \\sqrt{x} » → « √x »."""
    if "\\" not in t and "{" not in t and "_" not in t and "^" not in t:
        return t
    t = t.replace("\\sqrt{", "√{")
    t = re.sub(r"\\[A-Za-z]+", "", t)
    return "".join(t.replace("_", "").replace("^", "").replace("{", "").replace("}", "").split())


# ------------------------------------------------------------------ un repli
def replier(atomes, tient, convention=FIN, texte=None, espace=None, insecables=None, scinder=None, signes=None,
            couper=None):
    """Les LIGNES (listes d'atomes) d'un texte replié selon la règle.

    ``atomes`` : les morceaux du texte dans l'ordre (``Doc.wrap`` : ses mots ; ``riche`` : ses jetons) ;
    ``tient(atomes)`` : la ligne faite de ces atomes tient-elle dans sa largeur ? ;
    ``texte(atome)`` : son texte tel que l'œil le lit (par défaut l'atome lui-même) ;
    ``espace(atome)`` : une espace ordinaire le suit-il (par défaut oui ; un segment composé collé au texte qui le suit,
    « $L$/2 », n'en a pas : on ne coupe jamais là) ;
    ``insecables(atome)`` : les positions de ses espaces insécables (le dernier recours du repli de secours) ;
    ``scinder(atome, position)`` : (tête, queue), l'atome coupé à cette insécable (qui disparaît, comme une espace en
    fin de ligne) ;
    ``signes(atome)`` : les positions de ses signes de produit et de division (« · », « × », « / ») où le DERNIER CRAN du
    repli de secours peut le couper (R3) ; ``couper(atome, position)`` : (tête, queue), l'atome coupé à ce signe, le signe
    à sa place (``FIN`` : il finit la tête) et la tête COLLÉE à la queue (``espace(tête)`` faux).

    Le remplissage est glouton, comme avant, mais par GROUPES : les mots qu'aucune coupure permise ne sépare
    (``motif``) ; un groupe plus large que la ligne passe par le repli de secours (``secours``)."""
    if not atomes:
        return []
    if tient(atomes):
        return [list(atomes)]
    texte = texte or (lambda a: a)
    espace = espace or (lambda a: True)
    groupes = grouper(atomes, convention, texte, espace)
    lignes, cur = [], []
    for g in groupes:
        morceaux = [g] if tient(g) else secours(g, tient, convention, texte, espace, insecables, scinder, signes, couper)
        for i, m in enumerate(morceaux):
            if cur and not tient(cur + m):
                lignes.append(cur)
                cur = []
            cur = cur + m
            if i < len(morceaux) - 1 and not espace(m[-1]):
                # (R3) la tête d'une formule coupée par le dernier cran finit SA ligne : la coupure vue est celle que le
                # cran a choisie (le niveau de parenthèses le plus bas), jamais une autre que le remplissage recollerait
                lignes.append(cur)
                cur = []
    if cur:
        lignes.append(cur)
    return lignes


def _mots_visibles(atomes, texte, espace):
    """Les mots tels que l'œil les lit (les atomes collés, sans espace entre eux, n'en font qu'un) : [(texte, rang du
    premier atome, rang du dernier)]."""
    mots, debut, acc = [], 0, ""
    for k, a in enumerate(atomes):
        acc += texte(a)
        if espace(a) or k == len(atomes) - 1:
            mots.append((acc, debut, k))
            debut, acc = k + 1, ""
    return mots


def grouper(atomes, convention=FIN, texte=None, espace=None):
    """Les GROUPES d'un texte (listes d'atomes) : une coupure n'est possible qu'entre deux groupes."""
    texte = texte or (lambda a: a)
    espace = espace or (lambda a: True)
    mots = _mots_visibles(atomes, texte, espace)
    ts = [m[0] for m in mots]
    groupes, debut = [], 0
    for i in range(len(mots) - 1):
        if ts[i] and ts[i + 1] and motif(ts, i, convention) is not None:
            continue
        groupes.append(atomes[mots[debut][1]:mots[i][2] + 1])
        debut = i + 1
    groupes.append(atomes[mots[debut][1]:])
    return groupes


def secours(groupe, tient, convention=FIN, texte=None, espace=None, insecables=None, scinder=None, signes=None,
            couper=None):
    """Le REPLI DE SECOURS (D5) d'un groupe plus large que la ligne : ses morceaux, chacun posé sur sa ligne. Il coupe
    devant un « = » (le dernier qui laisse une tête qui tient), sinon à la dernière espace ordinaire qui tient, sinon à
    une espace insécable (de préférence là où la règle couperait) ; jamais dans un mot — puis, DERNIER CRAN (R3), dans une
    formule d'un seul tenant, après un signe de produit, puis de division, du niveau de parenthèses le plus bas
    (``signes``, ``couper``) ; jamais dans un nom."""
    texte = texte or (lambda a: a)
    espace = espace or (lambda a: True)
    morceaux, reste = [], list(groupe)
    while not tient(reste):
        coupe = _point_de_secours(reste, tient, convention, texte, espace, insecables, scinder, signes, couper)
        if coupe is None:
            break                                # un mot seul plus large que la ligne, sans signe : il reste entier
        tete, reste = coupe
        morceaux.append(tete)
    morceaux.append(reste)
    return morceaux


def _point_de_secours(reste, tient, convention, texte, espace, insecables, scinder, signes=None, couper=None):
    """(tête, reste) : la coupure de secours de ``reste`` ; None : aucune ne laisse une tête qui tient."""
    # 1. devant un « = » ; 2. à la dernière espace ordinaire qui tient
    ordinaires = [k for k in range(len(reste) - 1) if espace(reste[k])]
    for regle in ("devant =", "espace"):
        for k in reversed(ordinaires):
            if regle == "devant =" and not texte(reste[k + 1]).startswith("="):
                continue
            if tient(reste[:k + 1]):
                return reste[:k + 1], reste[k + 1:]
    # 3. à une espace insécable : de préférence là où la règle couperait
    candidats = []
    for k, a in enumerate(reste if insecables is not None and scinder is not None else ()):
        positions = insecables(a)
        if not positions:
            continue
        sous = re.split("[" + INSECABLES + "]", texte(a))
        for j, p in enumerate(positions):
            tete_a, queue_a = scinder(a, p)
            if not texte(tete_a).strip() or not texte(queue_a).strip():
                continue                         # (une insécable en bord de mot : rien à couper là)
            tete = reste[:k] + [tete_a]
            if tient(tete):
                prefere = j + 1 < len(sous) and bool(sous[j]) and bool(sous[j + 1]) and permise(sous, j, convention)
                candidats.append((prefere, k, j, tete, [queue_a] + reste[k + 1:]))
    if candidats:
        candidats.sort(key=lambda c: (c[0], c[1], c[2]))
        return candidats[-1][3], candidats[-1][4]
    # 4. le DERNIER CRAN (R3) : dans une formule d'un seul tenant
    if signes is None or couper is None:
        return None
    return _dernier_cran(reste, tient, texte, signes, couper)


def _dernier_cran(reste, tient, texte, signes, couper):
    """(R3) (tête, reste) : ``reste`` coupé DANS un atome, à un signe de produit (« · », « × »), puis de division
    (« / »), du niveau de parenthèses le plus bas — compté sur le texte de ``reste`` depuis son début : une parenthèse
    ouverte plus haut et fermée dans ``reste`` le fait descendre sous 0 — ; à un niveau donné, le dernier signe qui
    laisse une tête qui tient ; le niveau suivant seulement si aucun ne le fait. Jamais au bord d'un atome (le signe y
    serait seul), jamais ailleurs qu'à un signe (un nom, « Mpl,y,Rd », n'en a pas). None : aucun signe ne laisse une
    tête qui tient (le mot reste entier)."""
    candidats, prof = [], 0
    for k, a in enumerate(reste):
        t = texte(a)
        permis = set(signes(a))
        for j, ch in enumerate(t):
            if ch in "([":
                prof += 1
            elif ch in ")]":
                prof -= 1
            elif j in permis and 0 < j < len(t) - 1:
                candidats.append((prof, 0 if ch in PRODUITS else 1, k, j))
    for niveau in sorted({c[:2] for c in candidats}):
        for _p, _s, k, j in sorted((c for c in candidats if c[:2] == niveau), key=lambda c: (c[2], c[3]), reverse=True):
            tete_a, queue_a = couper(reste[k], j)
            tete = reste[:k] + [tete_a]
            if tient(tete):
                return tete, [queue_a] + reste[k + 1:]
    return None


# ------------------------------------------------------------------ le texte ordinaire (``Doc.wrap``, les tableaux A3)
def positions_insecables(mot):
    return [k for k, c in enumerate(mot) if c in INSECABLES]


def scinder_mot(mot, k):
    return mot[:k], mot[k + 1:]


class Colle(str):
    """(R3) La tête d'un mot coupé par le dernier cran du repli de secours : COLLÉE au morceau qui la suit — aucune
    espace ne s'écrit entre eux s'ils se retrouvent sur une même ligne (le mot se relit tel qu'il était)."""


def positions_signes(mot):
    """(R3) Les signes de produit et de division d'un mot (« · », « × », « / ») : là où le dernier cran du repli de
    secours peut le couper."""
    return [k for k, c in enumerate(mot) if c in PRODUITS or c == DIVISION]


def couper_mot(mot, k, convention=FIN):
    """(R3) ``mot`` coupé à son signe ``k`` : (tête collée, queue) — le signe finit la tête (``FIN``) ou ouvre la queue
    (``TETE``)."""
    if convention == FIN:
        return Colle(mot[:k + 1]), mot[k + 1:]
    return Colle(mot[:k]), mot[k:]


def joindre(mots):
    """Le texte d'une ligne de mots : une espace entre deux mots, aucune après une tête collée (``Colle``)."""
    return "".join(m + ("" if isinstance(m, Colle) else " ") for m in mots).strip()


def lignes_texte(s, tient, convention=FIN):
    """Un texte ordinaire replié : ses lignes (textes), coupées aux seules espaces ordinaires que la règle permet (repli
    de secours compris : son dernier cran coupe une formule d'un seul tenant à un signe, R3). ``tient(ligne)`` : ce texte
    tient-il dans la largeur ? (``Doc.wrap``)"""
    mots = [m for m in s.split(" ") if m]

    def tient_mots(ms):
        return tient(joindre(ms))
    return [joindre(l) for l in replier(mots, tient_mots, convention, espace=lambda m: not isinstance(m, Colle),
                                        insecables=positions_insecables, scinder=scinder_mot, signes=positions_signes,
                                        couper=lambda m, k: couper_mot(m, k, convention))]


def coupures_permises(s, convention=FIN):
    """Les découpes d'un texte ordinaire en deux lignes que la règle permet : [(début, fin)] (une formule d'en-tête de
    tableau A3, ``tableau_calcul._couper``)."""
    mots = [m for m in s.split(" ") if m]
    return [(" ".join(mots[:i + 1]), " ".join(mots[i + 1:])) for i in range(len(mots) - 1) if permise(mots, i, convention)]
