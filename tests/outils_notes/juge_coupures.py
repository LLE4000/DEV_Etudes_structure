# -*- coding: utf-8 -*-
"""Le JUGE des coupures de ligne des notes (lot DH, G1) — écrit UNE fois, INDÉPENDANT de la règle qu'il juge (LA règle
« où une ligne peut finir », ``ndc_pdf/coupures.py`` : lot DH, étape 3, K3.1) : il ne la lit pas, il raisonne par la
FORME de ce que l'œil lit, sans liste d'unités ni de mots désignant un numéro faite à la main (la règle, elle, en a une,
assumée : ses désaccords avec ce juge sont écrits, un à un, dans ``tests/test_coupures.py``).

Il juge chaque COUPURE VUE : la ligne ``a`` d'un repli et la ligne ``b`` qui la suit, posées l'une sous l'autre
(``replis.coupures_vues``, la trace des replis), et chaque texte TRONQUÉ par « … » qui est posé.

LES FAUTES (le motif dit laquelle) :
- « = » en fin de ``a`` devant une VALEUR (``b`` commence par un nombre — suivi au plus de son unité liée par une
  espace insécable, « 3,00 m » — qui n'ouvre pas une formule ; ou par une valeur écrite par son CALCUL, une expression
  faite de nombres et d'opérateurs SANS AUCUNE LETTRE, « 400/(989,8/1) », « (3,2 + 1,1)/9,8 », ou un vecteur
  « (−0,9996 ; 0,0287 ; 0) » : constat de relecture du 18/12/2026, la note sans les taux écrit un rapport repris par son
  quotient) ; couper après « = » devant une FORMULE (une expression qui porte un symbole) reste permis (ISO 80000-2) ;
- une RELATION en fin de ``a`` (≤ ≥ < > ≈ ≠ →), quoi qui suive : elle ouvre la ligne suivante, elle ne finit jamais une
  ligne (décision D3 du chef de lot, 17/12/2026) ;
- un SYMBOLE en fin de ``a`` séparé de « = valeur » qui ouvre ``b`` (« Fz » / « = 25,00 kN ») — une ouvrante collée
  devant lui ne le cache pas (« (Fz ») ;
- un NOMBRE en fin de ``a`` séparé du MOT qui ouvre ``b`` : une unité ou la chose comptée (« 130,3 » / « N/mm² »,
  « 100 » / « kg/(mm·cm) », « 3 » / « tronçons ») — un mot est tout ce qui commence par une lettre, µ, °, % ou ‰,
  hors des MOTS-OUTILS (``MOTS_OUTILS`` : la classe fermée des articles, prépositions, conjonctions et auxiliaires,
  qui ne sont ni une unité ni une chose comptée) ;
- un NOMBRE COUPÉ DANS SES MILLIERS : un nombre de 1 à 3 chiffres en fin de ``a``, un groupe de 3 chiffres en tête de
  ``b`` (« = 2 » / « 560,0 kN » se lit 2 puis 560 ; décision D9 du 17/12/2026) ;
- une DÉSIGNATION en fin de ``a`` séparée de son NUMÉRO qui ouvre ``b`` : un sigle en capitales, élidé ou non
  (« EN » / « 1993-1-8 », « de l'EN » / « 1168 », « IPE » / « 300 »), « § », « Ø », une capitale seule (« L » /
  « 120x120x15 »), un boulon et sa classe (« M20 » / « 8.8 ») ; le numéro peut commencer par une capitale suivie d'un
  chiffre (« C.1 ») ou être une capitale seule suivie d'un nombre (« NBN » / « B 51-001 ») ;
- le TRAIT D'UNION d'une référence coupé (« 1993- » / « 1-8 ») ;
- une ligne qui COMMENCE par « ; », « : », « ? », « ! » ou « » » ; une ligne qui FINIT sur « ( », « [ » ou « « » ;
- la CONVENTION de chaque repli pour ×, + et − (décision Q1 du chef de lot, 16/12/2026 ; ``CONVENTION``) : ``Doc.wrap``
  (notes A3, notes du kit) et les replis de ces notes écrits à part (l'en-tête d'un tableau A3, le bandeau de la note A4
  des assemblages) laissent le signe en FIN de ligne — une de leurs lignes qui COMMENCE par × + − est une faute ;
  ``riche`` (béton, bois…), ses formules, les ``Paragraph`` et la légende des diagrammes des fondations de grue le
  gardent en TÊTE de la ligne suivante — une ligne qui FINIT par × + − en est une ;
- un texte TRONQUÉ par « … » et posé, sauf l'EXCEPTION NOMMÉE (décision D6 du 17/12/2026) : un champ LIBRE
  d'identification (projet, partie, chantier, nom du cas) abrégé dans un cartouche (zone « cartouche »), CHACUN de ses
  champs (les morceaux séparés par « · ») écrit en entier sur la page 1 — son texte recollé : ses lignes bout à bout. Le
  champ libre est DÉCLARÉ par la mise en page qui le pose (le relevé le porte : ``libre``) ; un texte que le site compose,
  tronqué dans le cartouche, reste une faute même si ses morceaux sont écrits en page 1 (constat de relecture du
  18/12/2026 : l'exception excusait toute troncature du cartouche dont les morceaux se lisaient en page 1)."""
import re

RELATIONS = ("=", "≤", "≥", "<", ">", "≈", "≠", "→")
# la convention de chaque repli (décision Q1) : « fin » — le signe finit la ligne ; « tête » — il ouvre la suivante
CONVENTION = {"wrap": "fin", "tableau": "fin", "bandeau": "fin",
              "riche": "tête", "formule": "tête", "paragraphe": "tête", "legende": "tête"}
SIGNES = ("×", "+", "−", "-")                   # Q1 (« - » : le trait d'union tapé pour un moins, seul entre deux espaces)
_OPS_DANS = set("×·/+−*^=")
_INSECABLES = "\u00a0\u202f\u2009\u2060"
_NOMBRE = re.compile(r"^[(\[]?[−\-+±]?\d+(?:[" + _INSECABLES + r"]\d{3})*(?:[,.]\d+)?$")
_DEBUT_NOMBRE = re.compile(r"^[−\-+±]?\d")
# l'unité LIÉE à son nombre par une insécable (« 3,00 m », « 1 234,5 kN ») : le nombre reste une valeur
_UNITE_LIEE = re.compile(r"[" + _INSECABLES + r"](?:[^\W\d_]|[µ°%‰]).*$")
_SIGLE = re.compile(r"^(?:[A-Z]{2,5}|[A-Z]|§+|Ø|n°|N°)$")
_NUMERO_CAPITALE = re.compile(r"^[A-Z]\.?\d")                  # « C.1 », « A2 »
_BOULON = re.compile(r"^M\d{1,2}$")
_CLASSE = re.compile(r"^\d{1,2}\.\d$")
_PETIT_NOMBRE = re.compile(r"^[(\[]?[−\-+±]?\d{1,3}$")         # 1 à 3 chiffres : la tête d'un nombre en milliers
_GROUPE_3 = re.compile(r"^\d{3}(?!\d)")                          # un groupe de 3 chiffres (« 560,0 », « 000 »)
_FIN_RELATION = tuple(RELATIONS[1:])
# la classe FERMÉE des mots-outils du français : ni une unité, ni une chose comptée (un nombre suivi de « et », « à »,
# « pour »… n'est pas un nombre séparé de son mot)
MOTS_OUTILS = frozenset("""
a à afin ainsi alors après au aucun aucune aussi autre aux avant avec car ce ces cet cette chaque comme contre dans de
des dès donc dont du elle en entre est et été être hors il ils jusqu la le les leur lorsque mais même ne ni non nous on
ou où par parce pas pendant peut plus pour puis qu quand que qui sa sans se selon ses si soit son sont sous sur ta tandis
tant toute toutes tous tout très un une vers via voire
""".split())


# ------------------------------------------------------------------ ce que l'œil lit
_CMD = re.compile(r"\\(?:rm|t|res|mathrm|text|bf)\{")


def visible(s):
    """Le texte d'une ligne tel que l'œil le lit : les segments composés (« $…$ », le mini-LaTeX de ``mathx``) sans
    leur balisage (indices et exposants écrits à la suite, « \\sqrt{x} » → « √x »)."""
    if "$" not in s and "\\" not in s and "_{" not in s and "^{" not in s:
        return s
    s = s.replace("$", "")
    s = s.replace("\\sqrt{", "√{").replace("\\cdot", "⋅")          # (31/12/2026) le produit d'une formule composée : un opérateur
    s = _CMD.sub("{", s)
    s = re.sub(r"\\[A-Za-z]+", "", s)
    s = s.replace("_{", "").replace("^{", "").replace("_", "").replace("^", "")
    return s.replace("{", "").replace("}", "")


def mots(ligne):
    """Les mots d'une ligne : séparés par l'espace ordinaire seule (une insécable lie)."""
    return [m for m in visible(ligne).strip().split(" ") if m]


def _sans_ponct_fin(t):
    return t.rstrip(",;:.)]»")


def est_nombre(t):
    return bool(_NOMBRE.match(t))


def est_valeur(toks, k=0):
    """``toks[k:]`` commence-t-il par une VALEUR : un nombre (éventuellement suivi d'une ponctuation) qui n'ouvre pas une
    formule (le mot suivant n'est pas un opérateur, le nombre n'en porte pas) ?"""
    if k >= len(toks):
        return False
    t = toks[k]
    if not _DEBUT_NOMBRE.match(t):
        return False
    coeur = _UNITE_LIEE.sub("", _sans_ponct_fin(t)).rstrip("%")
    if any(c in _OPS_DANS for c in coeur[1:]) or not est_nombre(coeur):
        return False
    # (« · » posé entre deux espaces est un SÉPARATEUR, comme une virgule : « wz = 1,31 · npl = 0,4041 · Cyy »)
    return not (k + 1 < len(toks) and toks[k + 1] in _OPERATEURS)


_OPERATEURS = ("×", "⋅", "/", "+", "−", "-", "*", "^")


def _sans_lettre(t):
    """Un mot fait de chiffres, d'opérateurs, de parenthèses et d'exposants, sans aucune lettre (« 108/(5382/1) »)."""
    return any(ch.isdigit() for ch in t) and not any(ch.isalpha() for ch in t)


def est_calcul(toks, k=0):
    """``toks[k:]`` commence-t-il par une valeur écrite par son CALCUL : des mots sans lettre (``_sans_lettre``) reliés
    par des opérateurs posés entre deux espaces, jusqu'au premier mot qui n'est pas un opérateur (« · » ou « ; »
    séparateurs, une unité, la fin) ? Un symbole après un opérateur (« 2 × fy ») en fait une formule."""
    if k >= len(toks) or not _sans_lettre(toks[k]):
        return False
    while k + 1 < len(toks) and toks[k + 1] in _OPERATEURS:
        if k + 2 >= len(toks) or not _sans_lettre(toks[k + 2]):
            return False
        k += 2
    return True


def est_mot(t):
    """Un MOT : commence par une lettre, µ, °, % ou ‰ — et n'est pas un mot-outil."""
    if not t:
        return False
    c = t[0]
    if not (c.isalpha() or c in "µ°%‰"):
        return False
    return t.strip(",;:.").lower() not in MOTS_OUTILS


def est_symbole(toks):
    """La fin de ``toks`` est-elle un SYMBOLE seul (« Fz », « Cyy », « MY,R », « (Fz » : une ouvrante collée devant lui
    ne le cache pas) : des lettres, sans opérateur, et pas le dernier terme d'un calcul (aucun opérateur arithmétique
    juste avant) ?"""
    if not toks:
        return False
    t = toks[-1].lstrip("([«")
    if not any(c.isalpha() for c in t) or any(c in _OPS_DANS or c in "()" for c in t) or est_nombre(t):
        return False
    if t.lower() in MOTS_OUTILS:
        return False
    return not (len(toks) >= 2 and toks[-2] in _OPERATEURS[:-1])


# ------------------------------------------------------------------ une coupure
_ELISION = re.compile(r"^[lLdDjJ][’']")
_TIRETS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"})


def juger(sorte, a, b):
    """Les motifs fautifs de la coupure entre ``a`` et ``b`` (lignes d'un repli de sorte ``sorte`` : « wrap »,
    « riche », « formule », « paragraphe », « tableau », « legende », « bandeau »)."""
    ta, tb = mots(a.translate(_TIRETS)), mots(b.translate(_TIRETS))
    if not ta or not tb:
        return []
    fa, db = ta[-1], tb[0]
    # un « = » COLLÉ à son symbole (« Fz= ») finit la ligne comme un « = » seul ; un sigle ÉLIDÉ (« l'EN », « d'IPE »)
    # est le sigle (constat de relecture du 16/12/2026)
    if fa != "=" and fa.endswith("=") and any(ch.isalpha() for ch in fa):
        fa = "="
    fa = _ELISION.sub("", fa) if _ELISION.match(fa) and len(fa) > 2 else fa
    out = []
    if fa == "=" and (est_valeur(tb) or est_calcul(tb)):
        out.append("« = » en fin de ligne devant une valeur")
    elif fa.endswith(_FIN_RELATION):
        out.append("relation en fin de ligne")              # (D3 : quoi qui suive — elle ouvre la ligne suivante)
    if db == "=" and est_symbole(ta):
        k = 1
        # (« = » suivi d'une valeur écrite par son calcul n'est pas lu ici : c'est la ligne de suite d'une substitution
        #  — D2, « = (−15,1581 · 12 + …)/(12 + …) » sous « y_G = Σ A_i y_i / Σ A_i » —, que la règle permet)
        while k + 1 < len(tb) and tb[k + 1] == "=" and not est_valeur(tb, k):    # « = Mz = 0 kNm »
            k += 2
        if est_valeur(tb, k):
            out.append("symbole séparé de « = valeur »")
    if est_nombre(fa) and est_mot(db):
        out.append("nombre séparé du mot qui le suit")
    if _PETIT_NOMBRE.match(fa) and _GROUPE_3.match(db):
        out.append("nombre coupé dans ses milliers")
    if (_SIGLE.match(fa) and (db[:1].isdigit() or _NUMERO_CAPITALE.match(db)
                              or (re.match(r"^[A-Z]$", db) and len(tb) > 1 and tb[1][:1].isdigit()))) \
            or (_BOULON.match(fa) and _CLASSE.match(_sans_ponct_fin(db))):
        out.append("désignation séparée de son numéro")
    if re.search(r"[\w]-$", fa) and db[:1].isdigit():
        out.append("trait d'union d'une référence coupé")
    if b.lstrip()[:1] in (";", ":", "?", "!", "»"):
        out.append("ligne qui commence par une ponctuation haute ou « » »")
    if a.rstrip()[-1:] in ("(", "[", "«"):
        out.append("ligne qui finit sur une ouvrante")
    if CONVENTION.get(sorte) == "fin" and db in SIGNES and len(tb) > 1:
        out.append("signe × + − en tête de ligne (repli du kit : le signe finit la ligne)")
    if CONVENTION.get(sorte) == "tête" and fa in SIGNES and len(ta) > 1:
        out.append("signe × + − en fin de ligne (repli riche : le signe ouvre la ligne suivante)")
    return out


# les cas de la règle elle-même (les gardes les rejouent : une forme oubliée rougit) — (sorte, a, b, motifs attendus)
CAS = [
    ("wrap", "Fz =", "25,00 kN", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "Fz=", "25,00 kN", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "selon l'EN", "1993-1-8 § 4.5", ["désignation séparée de son numéro"]),
    ("wrap", "selon l’EN", "1993-1-8", ["désignation séparée de son numéro"]),
    ("wrap", "contrainte 174,3", "N/mm² dans la soudure", ["nombre séparé du mot qui le suit"]),
    ("wrap", "M = 12,0 kN·m", "× 0,9 = 10,8", ["signe × + − en tête de ligne (repli du kit : le signe finit la ligne)"]),
    ("tableau", "R·(e/2", "− uV)", ["signe × + − en tête de ligne (repli du kit : le signe finit la ligne)"]),
    ("legende", "position 1 —", ": l'appui A recule", ["ligne qui commence par une ponctuation haute ou « » »"]),
    ("riche", "M = 12,0 ×", "0,9", ["signe × + − en fin de ligne (repli riche : le signe ouvre la ligne suivante)"]),
    ("wrap", "L = 6,00 m pour", "la travée", []),
    # (constat de relecture du 18/12/2026) une valeur écrite par son CALCUL — sans aucune lettre — reste avec son « = » ;
    # une FORMULE (un symbole) peut ouvrir la ligne suivante
    ("wrap", "η = Fw,Ed / Fw,Rd =", "(3,2 + 1,1)/9,8", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "… wy = 1,144 · npl =", "108/(5382/1) · aLT = 0,9982", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "… t = (0,0203 ; 0,7068 ; 0,7071) · e =", "(−0,9996 ; 0,0287 ; 0)", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "… de raideur k =", "3·E·I·L/(a²·(L − a)²) à l'abscisse", []),
    ("wrap", "M =", "2 × fy × W", []),
    # (lot DH, étape 3, après LA règle : les formes que le juge voit désormais)
    ("wrap", "x =", "3,00\u00a0m du nu de l'appui", ["« = » en fin de ligne devant une valeur"]),
    ("wrap", "c = 225 mm <", "1,5·hef = 450 mm", ["relation en fin de ligne"]),
    ("wrap", "assemblage", "→ pied SEMI-RIGIDE", []),
    ("riche", "effort tranchant (Fz", "= 25,00 kN) repris", ["symbole séparé de « = valeur »"]),
    ("formule", "$\\sigma_{v0}$ = Σ γ \\cdot h", "= 19 \\cdot 1,31 + 19 \\cdot 0,69 = 38 kPa", []),      # (31/12/2026) une substitution
    ("formule", "$\\sigma_{v0}$", "= 38 kPa", ["symbole séparé de « = valeur »"]),
    ("wrap", "N = 2", "560,0 kN au total", ["nombre coupé dans ses milliers"]),
    ("wrap", "soit 1", "234,5 kN", ["nombre coupé dans ses milliers"]),
    ("wrap", "de la figure C.1 de l'EN", "1168 pour chaque type", ["désignation séparée de son numéro"]),
    ("wrap", "selon la NBN", "B 51-001", ["désignation séparée de son numéro"]),
    ("wrap", "les cas 1, 2 et", "3 sont joués", []),
]


# ------------------------------------------------------------------ un document
def fautes(doc):
    """Les fautes d'un document du corpus : [(motif, texte, page, où)] — ``texte`` : les deux lignes (« a ⏎ b ») ou le
    texte tronqué tel que posé."""
    from outils_notes.replis import coupures_vues
    from outils_notes.registre import masque
    rel = doc.releve
    out = []
    for (sorte, page, x, y, taille, a, b, zone, k) in coupures_vues(rel, doc.lecture):
        for motif in juger(sorte, a, b):
            texte = f"{visible(a)} ⏎ {visible(b)}"
            if _nom_zone(rel, zone) == "cartouche":
                texte = masque(texte)
            out.append((motif, texte, page, (round(x, 1), round(y, 1), round(taille, 2))))
    out += tronques(doc)
    return out


def _nom_zone(rel, z):
    return rel["zones"][z]["nom"] if isinstance(z, int) and 0 <= z < len(rel["zones"]) else "calcul"


_CHAMPS = re.compile(r"\s+·\s+")


def recolle(t):
    """Un texte recollé, pour y chercher un champ : sans aucune espace (un champ replié sur la page s'y lit d'un trait,
    ses lignes mises bout à bout)."""
    return "".join(t.split())


def champs_ecrits(complet, garde):
    """CHACUN des champs de ``complet`` (les morceaux séparés par « · » : « projet · partie ») est-il écrit en entier dans
    ``garde``, le texte recollé de la page 1 (décision D6 du 17/12/2026 : l'exception se vérifie champ par champ) ?"""
    champs = [c for c in _CHAMPS.split(visible(complet).strip()) if c.strip()]
    return bool(champs) and all(recolle(c) in garde for c in champs)


def excuse(tronque, garde):
    """L'EXCEPTION NOMMÉE (décision D6) pour une troncature relevée dans le cartouche : un champ LIBRE déclaré par la mise
    en page qui le pose (``libre``), CHACUN de ses champs écrit en entier dans ``garde`` (le texte recollé de la page 1)."""
    return bool(tronque.get("libre")) and champs_ecrits(tronque["complet"], garde)


# les cas de l'exception (les gardes les rejouent) — (troncature relevée, texte recollé de la page 1, excusée ?)
CAS_EXCEPTION = [
    ({"complet": "Halle A · Lot gros œuvre — bâtiment B2", "libre": True}, "ProjetHalleA·LotgrosœuvrebâtimentB2",
     False),
    ({"complet": "Halle A · Lot gros œuvre", "libre": True}, "HalleA,LotgrosœuvreetlecasC1", True),
    ({"complet": "Halle A · Lot gros œuvre", "libre": False}, "HalleA,LotgrosœuvreetlecasC1", False),
    ({"complet": "en L : 3,60 m en 4 travées de 0,90 m · 8 montants", "libre": False},
     "enL:3,60men4travéesde0,90m;8montants", False),
    ({"complet": "Halle A · Lot gros œuvre", "libre": True}, "HalleA", False),
]


def tronques(doc):
    """Les textes tronqués par « … » POSÉS dans le PDF, hors de l'exception nommée du cartouche."""
    from outils_notes.registre import masque
    rel = doc.releve
    poses = {}
    for t in rel["textes"]:
        poses.setdefault(t[5], []).append(t)
    for li in rel["lignes"]:
        if li["sorte"] == "riche":
            poses.setdefault(li["texte"], []).append((li["page"], li["x"], li["y"], li["taille"], 0, li["texte"], None,
                                                     li["zone"]))
    garde = None
    out, vus = [], set()
    for tr in rel["tronques"]:
        for t in poses.get(tr["tronque"], ()):
            cle = (t[0], round(t[1], 1), round(t[2], 1), tr["tronque"])
            if cle in vus:
                continue
            vus.add(cle)
            zone = _nom_zone(rel, t[7])
            texte = visible(tr["tronque"])
            if zone == "cartouche":
                if garde is None:
                    garde = recolle(" ".join(ln[4] for ln in doc.lecture[0]["lignes"])) if doc.lecture else ""
                if excuse(tr, garde):
                    continue                    # l'exception nommée : un champ libre déclaré, écrit en entier en page 1
                texte = masque(texte)
            out.append(("texte tronqué par « … »", texte, t[0], (round(t[1], 1), round(t[2], 1), round(t[3], 2))))
    return out


def correction(doc, motif):
    """La correction du plan qui retirera la faute : K3.3 (la convention Q1 de chaque repli), K3.1 sinon."""
    return "K3.3" if motif.startswith("signe") else "K3.1"


def liens_faux(rel):
    """Les lignes posées (riche, formule) dont le texte n'est PAS la ligne de leur repli : le lien ligne → repli du relevé
    est faux (constat de relecture du 16/12/2026 : il passait par l'adresse d'objets temporaires). [(page, texte posé,
    ligne du repli)]."""
    out = []
    for li in rel["lignes"]:
        k, i = li.get("repli"), li.get("rang")
        if k is None or i is None:
            continue
        rp = rel["replis"][k]["lignes"] if 0 <= k < len(rel["replis"]) else []
        if not (0 <= i < len(rp)) or rp[i] != li["texte"]:
            out.append((li["page"], li["texte"], rp[i] if 0 <= i < len(rp) else None))
    return out
