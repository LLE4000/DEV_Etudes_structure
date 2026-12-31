# -*- coding: utf-8 -*-
"""LA RÈGLE DES RELATIONS ÉCRITES (lot DH, étape 4, Traitement — constats de relecture « calcul » 1 à 3 et « écritures »
2 et 3, le 22/12/2026) — écrite UNE fois, nommée par les gardes qui la lisent : l'ÉCRAN
(tests/test_relations_ecrites.py : les photos des cas de référence de tous les modules et des états provoqués) et les
NOTES (tests/outils_notes/juge_point.py, au corpus, par tests/test_point_decimal_notes.py). Ses CAS sont rejoués par les
deux.

UNE RELATION ÉCRITE SE LIT SUR SES NOMBRES ÉCRITS. « a ≤ b », « a > b »… entre deux NOMBRES, l'œil la vérifie sur ce
qu'il lit : les nombres écrits doivent la dire (la règle de ``acier.formats.f_ecart`` et de ``api_web/commun.ecart`` :
jamais « a < a »). Sont des fautes, en particulier :
- « N Ed 937,43 ≤ N b,z,Rd 937,4 kN » (un Ed saisi tel que saisi, un Rd au dixième : 937,4403 en mémoire, le moteur dit
  OK, le texte dit le contraire) ;
- « p max = 21,91 MPa ≤ fjd = 20,4 MPa » (une relation écrite en dur, quels que soient ses nombres) ;
- « néc. 203 > posé 203 mm² » (deux valeurs calculées arrondies égales sous une relation stricte) ;
- « gauge p3 88,6 ≥ 102,0 mm » (une relation écrite sans être lue).

CE QUI EST LU : « A [unité] REL [symbole [=]] B [unité] » dans une même ligne, A et B des nombres écrits à la française
(signe « − » ou « - », milliers à l'espace fine, insécable ou ordinaire par groupes de trois, virgule décimale), REL ∈ ≤ ≥
< > ; le symbole entre la relation et B n'a pas de chiffre (« fjd = », « N b,z,Rd », « posé »). NE SONT PAS des relations
lues :
- un A TERME d'une formule : un opérateur juste avant lui (« 2·a ≤ … », « x − 2 ≤ 3 », « 0,9 × 355 ≤ … ») — le « · »
  entouré d'espaces est un SÉPARATEUR (« 12,5 mm · 83 % »), pas un produit ;
- un B terme d'une formule : un opérateur juste après lui (« ≤ 0,9 × 355 », « ≥ 1,2·d0 », « > 42 · ε = 34,17 » : ε, le
  facteur d'un nombre SANS unité — après « 15 mm », c'est la donnée suivante, 31/12/2026) ; ou un B COLLÉ à une lettre
  (« < 2d = 40 mm », « ≥ 1,2d0 ») : le coefficient d'un symbole, pas un nombre (Traitement de l'étape 4, 22/12/2026 — la
  règle lisait « 35 mm < 2 » dans les notes des plats d'âme, 36 lieux mesurés au corpus complet) ;
- deux unités écrites DIFFÉRENTES (« 3 m ≤ 25 mm » n'est pas une relation entre ces deux nombres).

LA VALEUR NON ÉCRITE (constat « écritures » 3 : la colonne « Cellule » des contrôles de la grue écrivait « None ») : le
« None », « nan », « NaN », « undefined » ou « null » d'un langage, là où l'utilisateur lit, est une faute — sauf entre
« » (un texte saisi répété tel quel). (« inf » n'en est pas : c'est l'abréviation d'« inférieur », « dc,inf ».)"""
import re

# un nombre écrit à la française : signe, milliers par groupes de trois (espace fine, insécable ou ordinaire), virgule
NOMBRE = r"[−-]?\d{1,3}(?:[\u202f\u00a0 ]\d{3})+(?:,\d+)?|[−-]?\d+(?:,\d+)?"
UNITE = (r"(?:kN·m/m|kN·m|kNm/m|kNm|kN/m²|kN/m|kN|N/mm²|N/mm|daN|N|MPa|kPa|Pa|mm²|mm|cm²|cm|m²|m³|m|%|‰|°C|°|kg/m|kg|"
         r"t/m|t|T|h|j|s)")
# le symbole entre la relation et B : sans chiffre ni signe de calcul (« fjd = », « N b,z,Rd », « posé », « pas max = »)
_SYMBOLE = r"(?:[A-Za-zÀ-ÿΑ-ωµ_,.′'ʹ⁰-⁹₀-₉ₐ-ₜ ]{0,30}?=?\s*)?"
_REL = re.compile(r"(?<![\w,.])(?P<a>" + NOMBRE + r")(?P<ua>\s*" + UNITE + r"(?![\w²³]))?\s*(?P<r>≤|≥|<|>)\s*" + _SYMBOLE
                  + r"(?<![\w,.])(?P<b>" + NOMBRE + r")(?![\w,])(?P<ub>\s*" + UNITE + r"(?![\w²³]))?")
# un terme de formule : un opérateur juste AVANT A (« · » collé : un produit ; entouré d'espaces : un séparateur)
_AVANT_TERME = re.compile(r"(?:[×÷*/^+−-]\s*|·|–)$")      # (« – » : la borne d'un intervalle, « 95–100 % »)
# … ou juste APRÈS B (et son unité)
_APRES_TERME = re.compile(r"^(?:·|\s*[×÷*/^]|\s*[+−-]\s*[\w(])")
_FACTEUR_EPSILON = re.compile(r"^\s*·\s*ε(?!\w)")
_SEPARATEURS = re.compile(r"[\n¦|‖]")
# (pas « inf » : l'abréviation d'« inférieur » ; pas le mot-clé d'un FORMAT défini dans le texte, « (null : case vide) »)
# (26/12/2026, réunion de l'étape 5) … ou le BALISAGE d'un langage, imprimé tel quel : « V<sub>y</sub> −65 kN » s'est lu dans le
# bandeau d'une note des soudures, qui reprenait la phrase de l'écran sans en retirer les indices ; une entité (« &lt; ») relève
# du même défaut. Les balises d'un texte — jamais un « < » de relation (« a < b et c > d »)
_BALISAGE = r"</?(?:sub|sup|b|i|em|strong)>|<br ?/?>|</?(?:span|div)(?: [a-z-]+=\"[^\"]*\")*>|&(?:lt|gt|amp|nbsp|quot|#x?[0-9A-Fa-f]+);"
_NON_ECRITE = re.compile(r"(?<![\w«])(?:None|nan|NaN|undefined|null)(?![\w»])(?!\s*:)|" + _BALISAGE)


def valeur(s: str):
    """La valeur d'un nombre écrit (« 1 234,5 », « −0,875 ») ; None s'il n'en est pas un."""
    try:
        return float(s.replace("−", "-").replace("\u202f", "").replace("\u00a0", "").replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def relations(texte: str) -> list:
    """Les relations LUES d'un texte : [(début, fin, A, REL, B, vraie)] — ``vraie`` : la relation tient pour les nombres
    ÉCRITS. Une ligne à la fois (« ¦ », « | », « ‖ » séparent des cases)."""
    out = []
    texte = texte or ""
    pos = 0
    for ligne in _SEPARATEURS.split(texte):
        for m in _REL.finditer(ligne):
            ua, ub = (m.group("ua") or "").strip(), (m.group("ub") or "").strip()
            if ua and ub and ua != ub:
                continue
            if _AVANT_TERME.search(ligne[:m.start()]):
                continue
            if _APRES_TERME.match(ligne[m.end():]) or (not ub and _FACTEUR_EPSILON.match(ligne[m.end():])):
                continue
            x, y = valeur(m.group("a")), valeur(m.group("b"))
            if x is None or y is None:
                continue
            # « > 999 % » est l'écriture d'un taux HORS ÉCHELLE (``acier.note_a3.taux.pct_vu``) : une valeur, jamais le côté
            # droit d'une relation (« k = 100 > 999 % », deux cases « 850,5 % > 999 % » côte à côte)
            if m.group("r") == ">" and ub == "%" and y == 999:
                continue
            vraie = {"≤": x <= y, "≥": x >= y, "<": x < y, ">": x > y}[m.group("r")]
            out.append((pos + m.start(), pos + m.end(), m.group("a"), m.group("r"), m.group("b"), vraie))
        pos += len(ligne) + 1
    return out


def fausses(texte: str) -> list:
    """Les relations d'un texte que ses nombres écrits contredisent : [(début, fin, texte de la relation)]."""
    texte = texte or ""
    return [(i, j, texte[i:j]) for i, j, _a, _r, _b, vraie in relations(texte) if not vraie]


_GUILLEMETS = re.compile(r"«[^«»]*»")


def non_ecrites(texte: str) -> list:
    """Les valeurs NON ÉCRITES d'un texte (« None », « nan »… d'un langage ; une balise ou une entité imprimée telle
    quelle, « <sub> », « &lt; ») : [(début, fin, mot)] — hors « … » (un texte saisi, répété tel quel)."""
    t = _GUILLEMETS.sub(lambda m: " " * len(m.group(0)), texte or "")
    return [(m.start(), m.end(), m.group(0)) for m in _NON_ECRITE.finditer(t)]


# les cas de la règle elle-même : (texte, relations fausses attendues) — la suite de l'écran ET celle des notes les
# rejouent : une forme oubliée ou une relation vraie lue fausse rougit
CAS = [
    ("N Ed 937,43 ≤ N b,z,Rd 937,4 kN", ["937,43 ≤ N b,z,Rd 937,4 kN"]),
    ("N Ed 937,43 ≤ N b,z,Rd 937,44 kN", []),
    ("p max = 21,91 MPa ≤ fjd = 20,4 MPa", ["21,91 MPa ≤ fjd = 20,4 MPa"]),
    ("p max = 21,9 MPa > fjd = 20,4 MPa", []),
    ("Renfort au pieu · armatures sup. ‖ néc. 203 > posé 203 mm² ‖ PAS OK (G147)", ["203 > posé 203 mm²"]),
    ("néc. 203,4 > posé 203,2 mm²", []),
    ("gauge p3 88,6 ≥ 102,0 mm ; au poteau", ["88,6 ≥ 102,0 mm"]),
    ("gauge p3 88,6 mm < twP + 2·rP + dw = 102,0 mm", []),
    ("HSC 38,996 m ≤ 39 m", []),
    ("HSC 39 m ≤ 38,996 m", ["39 m ≤ 38,996 m"]),
    ("η = 0,999 ≤ 1", []),
    ("Σ ≤ 1 : OK", []),
    ("−34 mm < e + r = 28 mm", []),                             # (B après un symbole à « + » : pas lue)
    ("Y − dy − d0/2 = −34 mm < 28 mm", []),
    ("x − 2 ≤ 1", []),                                         # (A terme d'une formule)
    ("2·a ≤ 1", []),
    ("e1 = 22 mm ≥ 1,2·d0 = 26,4 mm", []),                     # (B terme d'une formule)
    ("articulation à justifier : e1 du plat = 35 mm < 2d = 40 mm", []),   # (B collé à une lettre : le coefficient de d)
    ("e1 = 30 mm ≥ 1,2d0 = 26,4 mm", []),
    ("e1 = 20 mm ≥ 26,4 mm requis", ["20 mm ≥ 26,4 mm"]),       # (suivi d'une espace : un nombre lu)
    ("f = 12,5 mm ≤ 15 mm · 83 %", []),                        # (« · » entouré d'espaces : un séparateur)
    ("f = 15,5 mm ≤ 15 mm · OK", ["15,5 mm ≤ 15 mm"]),
    ("3 m ≤ 25 mm", []),                                       # (deux unités différentes)
    ("1 100 ≤ 1 150 mm", []),
    ("1 250 ≤ 1 150 mm", ["1 250 ≤ 1 150 mm"]),
    ("taux 100,0 % > 100 %", ["100,0 % > 100 %"]),
    ("σ = 120,3 N/mm² ≤ 0,9 × 235 N/mm²", []),
    ("p max = 20,45 MPa > fjd = 20,40 MPa", []),
    ("c / t âme = 331 / 8,6 = 38,49 > 42 · ε = 34,17 classe 4", []),      # (la limite de classe d'une paroi : un produit)
    ("f = 15,5 mm ≤ 15 mm · ε = 0,81", ["15,5 mm ≤ 15 mm"]),
    ("aire efficace filière élément 95–100 % > 100 %", []),       # (une légende : l'intervalle, puis « > 100 % »)
    ("ELS bureau k = 100 > 999 % à titre indicatif", []),          # (« > 999 % » : un taux hors échelle, une valeur)
    ("tronçon 1 haut 850,5 % > 999 % > 999 %", []),
]
CAS_NON_ECRITES = [
    ("lit inférieur · support ≤ largeur entre les étriers None 425 mm 1 096 mm", ["None"]),
    ("Cellule — 425 mm", []),
    ("nom saisi « None »", []),
    ("valeur nan", ["nan"]),
    ("Nantes, nanomètre, Inference", []),
    ("dc,inf en bas ; armatures inf. 10Ø20", []),
    ("lignes : un libellé et une valeur par colonne (null : case vide)", []),
    ("Cellule null 425 mm", ["null"]),
    # (26/12/2026) le balisage imprimé tel quel
    ("½ par plat (symétrie établie) · charge totale V<sub>y</sub> −65 kN", ["<sub>", "</sub>"]),
    ("Hauteur utile : h &lt; 20 cm", ["&lt;"]),
    ("L&#x27;enrobage", ["&#x27;"]),
    ('un mot en <span class="u">mm</span>', ['<span class="u">', "</span>"]),
    ("si a < b et c > d, alors h <b ou b> 3", []),
    ("le texte cité « V<sub>y</sub> » reste", []),
    ("R&D, M&S ; a & b", []),
]
