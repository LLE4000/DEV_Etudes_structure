# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE du TEXTE HORS DE PROPOS dans les notes (lot DH, correction G1 du 16/12/2026 ; classe 2 de la
demande du 15/12/2026).

Sur les lignes du PDF rendu de chaque note du corpus (``tests/outils_notes/corpus.py``), le juge
``tests/outils_notes/juge_sans_taux.py`` :
- dans une note SANS les taux : ni « % », ni « taux », ni « attention », ni « dès N », ni « à l'entier » — et, PAR
  VALEUR, aucun nombre égal (à 0,001 près) à un taux η de la même note rendue AVEC les taux : la seule garde qui voit
  « Σ = 0,74 » (ces entrées-là portent la correction K2.5) ; et, PAR LA FORME (lot DH, étape 3, Q2 — décision Q-I a),
  aucun rapport écrit par sa valeur : une fin « sollicitant : Σ = 0,74 », une case Ed sans unité d'une interaction au
  récapitulatif, une ligne « η… = 0,46 » — hors des genres que la forme ne juge pas encore (``PAS_ENCORE_PAR_LA_FORME``,
  le CLIQUET : une liste qui ne fait que rétrécir, lue ici par git) ; la forme EXCUSE un coefficient nommé (« Cyy =
  1,003 »), sa reprise dans une substitution, la composante d'un vecteur unitaire et la valeur d'un dessin. Mesuré le
  18/12/2026 sur les 1 192 notes sans les taux du corpus figé de P0 : la forme trouve 235 valeurs de plus dans le
  choix de profilé (dont les 78 fins de (7.2), que la valeur ne voyait pas), 27 dans les assemblages (la liste), aucune
  ailleurs ; les excuses retirent 23 coïncidences du profil et les 6 des soudures. Mutations jouées dans une copie
  détachée : la somme de (7.2) remise dans la note sans les taux → ROUGE ; l'excuse du vecteur retirée → les 6 entrées
  des soudures reviennent ;
- dans TOUTES les notes : aucun « de le » ni « à le » devant un nom, aucun repère interne (décision Q3 a : « P-n »,
  « tranché par le bureau le », « module » + nom, « l'outil », « l'application », un chemin « x/y.py », une cellule
  « classeur C19 »).

L'IDENTITÉ D'UNE FAUTE (lot DH, étape 3, P0 — décision D8 b du 17/12/2026). Une faute par VALEUR fautive (chaque « % »,
chaque mot, chaque repère, chaque taux écrit en décimal ; une ligne qui en porte deux en donne deux), identifiée par
(document, motif, CONTEXTE) : le contexte de la valeur dans le TEXTE ENTIER auquel elle appartient (le texte d'un repli
recollé, ou le texte posé d'un seul tenant : ``tests/outils_notes/texte_entier.py``), en mots, chiffres masqués — ceux
de la règle unique du point (``regle_point.mots_autour``). Pourquoi : avant, une faute était identifiée par le texte de sa
LIGNE lue ; un repli qui déplaçait un mot la renommait sans qu'aucune faute ne change (84 entrées sur 467 notes
re-rendues : vérification du plan de l'étape 3). Un repère coupé par la fin de ligne porte le motif de son repère (sans
« coupé par la fin de ligne ») : coupé ou non, c'est la même faute, au même endroit de son texte entier. Ce qui est JUGÉ
n'a pas changé (preuve : docs/site/mesures/2026-12-18_identite_fautes_notes.md, le même multiensemble (document, valeur)
que l'ancien critère sur le même corpus complet). Contrôles PERMANENTS, sans corpus (``gardes.controler_identite``) : un
même document d'essai rendu à deux largeurs donne les mêmes clés de fautes, ses lignes lues changent, et la ligne lue prise
pour identité les changerait ; au corpus, aucune faute n'est identifiée par la ligne lue. Mutation jouée le 18/12/2026
dans une copie détachée (215 documents : garde-corps, plancher, notes A3 du choix de profilé), ``Doc.wrap`` et
``riche.envelopper`` repliés à 80 % : AUCUNE faute nouvelle (1 077 valeurs, toutes au registre ; la ligne lue prise pour
identité en aurait renommé 504) ; 10 « à retirer », des valeurs que le repli ne fait plus JUGER — 6 taux dont le « × » qui
les multiplie rejoint la ligne (``facteur`` lit la ligne), 4 repères d'un texte qui sort de son cadre et disparaît.
LIMITE CONNUE (mesure du 18/12/2026) : un repère coupé par la fin de ligne est lu sur CHAQUE repli du relevé, posé ou non —
la note SAF replie douze fois le même paragraphe pour le mesurer : 8 repères y comptent 12 fois chacun.

Le REGISTRE (``tests/donnees/registres/sans_taux_valeurs.json``) a été RECRÉÉ par son outil sur le corpus complet (lot
DH, étape 3, P0 : retiré puis recréé, seule recréation de l'étape) ; « le registre ne grandit pas » compte depuis cette
recréation. Chaque entrée porte sa correction (K2.1, K2.2, K2.4, K2.6) ou la question qui l'attendait, et « lu », son
contexte tel quel. La garde ROUGIT sur une faute absente du registre ET sur une entrée qui ne se reproduit plus.

Mesuré le 16/12/2026 (registre vidé, la garde rougit sur 38a8e33) : 5 075 lignes dans 1 200 documents (taux écrits en
décimal : 2 247 lignes dans 344 notes, « en attente de Q2 » ; repères internes : 2 767, K2.6). Mutation jouée dans une
copie : le verdict « CONFORME » redit son seuil, « (taux ≤ 100 %) » → ROUGE (10 lignes, notes sans les taux propres).

    /usr/bin/python3.12 tests/test_sans_taux_valeurs.py     (suite lente : le corpus, généré une fois par état du code)
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import gardes as G  # noqa: E402

NOM = "sans_taux_valeurs"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1500]}]" if info and not cond else ""))


# la règle elle-même (ses cas : formes du même repère, tirets, guillemets) et la lecture EN TRAVERS (constat du 16/12/2026)
from outils_notes import juge_sans_taux as JS  # noqa: E402

for t_, att_ in JS.CAS:
    vu_ = JS.regle(t_)
    chk(f"la règle : « {t_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)
# (lot DH, étape 4, Traitement du 22/12/2026) les repères que SEULES les notes lisent (« module » au sens de l'outil, une
# cellule de classeur dans la prose) : leurs cas, et ils n'entrent pas dans la règle que la garde de l'écran importe
for t_, att_ in JS.CAS_NOTES:
    vu_ = JS.regle_notes(t_)
    chk(f"la règle des notes : « {t_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)
chk("les repères des notes seules ne sont pas dans la règle de l'écran (``_REPERES``, que tests/test_reperes_ecrans.py "
    "importe) ; le juge des notes lit les deux", not set(m_ for m_, _r in JS._REPERES_NOTES) & set(m_ for m_, _r in JS._REPERES)
    and JS.REPERES_NOTES == JS._REPERES + JS._REPERES_NOTES)
_lus = [x_[0] for x_ in JS.valeurs("le calcul est celui du module · écart (C119, C120)", False, [])]
chk("le juge des notes les lit sur une ligne (« du module », « (C119, C120) »)",
    _lus == ["repère interne « module » au sens de l'outil", "repère interne : cellule de classeur dans la prose"], _lus)
chk("la règle : un repère que la fin de ligne coupe (« tranché par le ⏎ bureau le ») est lu sur le repli recollé",
    [m_ for m_, *_r in JS.reperes_coupes({"replis": [{"lignes": ["voir tranché par le", "bureau le 04/11/2026."]}]})]
    == ["repère interne « tranché par le bureau le »"])
_fs = JS.fautes(G._DocEssai(G.page_essai(), sans=True))
_vus = [(f[0], f[3]["ligne"]) for f in _fs]
chk("la lecture EN TRAVERS : « taux 85 % » tourné de 90° est lu dans une note sans les taux, comme le témoin couché",
    ("« % » dans une note sans les taux", "taux 85 % et e = 1.5 m") in _vus
    and ("« % » dans une note sans les taux", "témoin couché : marge 85 % et f = 2.5 m") in _vus, _vus)
chk("une faute par VALEUR : « taux 85 % … » donne « % » et « taux », chacun avec son contexte en mots (chiffres masqués)",
    sorted((f[0], f[1]) for f in _fs if f[3]["ligne"].startswith("taux")) ==
    [("le mot « taux » dans une note sans les taux", "⟦taux⟧ # % et"),
     ("« % » dans une note sans les taux", "taux # ⟦%⟧ et e =")], sorted((f[0], f[1]) for f in _fs))

# ------------------------------------------------------------------ PAR LA FORME et les EXCUSES (lot DH, étape 3, Q2)
def _page(*lignes):
    """Une page lue faite à la main (A3 paysage) : chaque ligne (x0, ligne de base, x1, texte), couchée, à 7,6 pt."""
    return {"n": 1, "w": 1190.55, "h": 841.89,
            "lignes": [(x0, y, x1, 7.6, t, [], (1.0, 0.0)) for x0, y, x1, t in lignes]}


def _jugees(etas, *lignes, forme=True, genre=None):
    """[(motif court, valeur)] que le juge relève sur la page faite de ``lignes`` (une note sans les taux du genre
    ``genre``)."""
    p = _page(*lignes)
    nommees = JS.valeurs_nommees([p], etas)
    court = {JS.MOTIF_TAUX: "valeur", JS.MOTIF_FORME: "forme"}
    return [(court.get(mo, mo), JS.normaliser(ln[4])[a:b])
            for ln, mo, a, b in JS.valeurs_page(p, True, etas, forme, nommees=nommees, genre=genre)]


_FIN_74 = (184, 100, 252, "sollicitant : Σ = 0,74"), (324, 100, 386, "résistant : limite = 1")
_ROW_N = (31, 200, 80, "n = NEd/Npl,Rd"), (184, 200, 230, "= 400/1835"), (327, 200, 353, "= 0,218")
_ROW_CYY = ((31, 300, 165, "Cyy = 1 + (wy − 1)·((2 − 1,6/wy·Cmy²·λ̄max −"), (31.6, 309.4, 125, "1,6/wy·Cmy²·λ̄max²)·npl − bLT)"),
            (184, 300, 300, "= 1 + (1,128 − 1) × ((2 − 1,6/1,128 × 1,013² ×"), (184, 309.4, 290, "0,4871) × 400/(1835/1) − 0)"),
            (327.4, 309.4, 353.7, "= 1,003"))
_ROW_BZ = ((31, 400, 80, "B′z = β·λ̄z²"), (184, 400, 240, "= 0,377 × 0,6307²"), (327, 400, 353, "= 0,1499"),
           (31, 409.4, 125, "φz = 1/(A′z + √(A′z² − B′z))"), (184, 409.4, 300, "= 1/(0,7116 + √(0,7116² − 0,1499))"),
           (327, 409.4, 353, "= 0,6313"))
_ROW_ETA2 = (31, 500, 80, "η2 = FEd/FRd"), (184, 500, 230, "= 119,6/322,2"), (327, 500, 353, "= 0,3712")
_RECAP = ((30, 600, 250, "10 Eurocode 3 · flexion composée et flambement (6.61)"), (270, 600, 295, "0,3883"),
          (330, 600, 334, "1"), (360, 600, 370, "OK"))
_VECTEUR = (31, 700, 400, "Repère du cordon « gauche » au point : n = (0,7071 ; 0 ; 0,7071) · t = (−0,7071 ; 0 ; 0,7071)")
_PROJ = (184, 720, 330, "= (−277,8 × 0,7071 − 187,4 × 0 − 247,9 ×"), (184, 729.4, 215, "0,7071)/6")
CAS_FORME = [
    ("une fin d'interaction écrite par sa valeur (« sollicitant : Σ = 0,74 » · « résistant : limite = 1 »)",
     ([], *_FIN_74), [("forme", "0,74")]),
    ("la fin d'une interaction de (7.2), « (η2 + 0,8·η1) = 0,55 »",
     ([], (184, 100, 262, "sollicitant : (η2 + 0,8·η1) = 0,55"), (324, 100, 386, "résistant : limite = 1,4")),
     [("forme", "0,55")]),
    ("la fin d'une vérification ordinaire, « sollicitant : FEd = 66,7 kN » : un effort, pas un rapport",
     ([], (184, 100, 262, "sollicitant : FEd = 66,7 kN"), (300, 100, 386, "résistant : FRd = 188,2 kN")), []),
    ("la fin écrite sans le rapport, « Σ ≤ 1 : OK »", ([], (184, 100, 230, "Σ ≤ 1 : OK")), []),
    ("la case Ed sans unité d'une interaction au récapitulatif (« 0,3883 | 1 | OK »)", ([], *_RECAP),
     [("forme", "0,3883")]),
    ("la case Ed écrite « Σ » au récapitulatif", ([], _RECAP[0], (270, 600, 275, "Σ"), *_RECAP[2:]), []),
    ("un tableau de nombres (cornière : « 57 | 0,7515 | 2,236 ») n'est pas un récapitulatif",
     ([], (449, 429, 456, "57"), (505, 429, 524, "0,7515"), (543, 429, 559, "2,236"), (736, 429, 745, "OK")), []),
    ("un renvoi « η1 = 0,459 (§ 6) »", ([], (418, 128, 500, "η1 = 0,459 (§ 6)")), [("forme", "0,459")]),
    ("une ligne de calcul « η2 = FEd/FRd = … = 0,3712 »", ([], *_ROW_ETA2), [("forme", "0,3712")]),
    # (constat de relecture du 18/12/2026) la ligne de somme de (7.2) écrite par sa valeur, SEULE (sans « η1 = … » au-dessus
    # pour la trahir) ; puis après une interaction finie par « ≤ 1 » : la forme la voit par sa tête
    ("la ligne de somme de (7.2) seule, « η2 + 0,8·η1 = … » puis « = 0,4319 »",
     ([], (31, 800, 90, "η2 + 0,8·η1 = η2 + 0,8·η1"), (184, 800, 330, "= 119,6/322,2 + 0,8 × 46,32 × 10³/(388,7 × 235/1)"),
      (327, 800, 353, "= 0,4319")), [("forme", "0,4319")]),
    ("… après une interaction finie par « ≤ 1 »",
     ([], (31, 780, 90, "Σ = NEd/(χy·NRk/γM1) + kyy·My,Ed/(χLT·My,Rk/γM1)"), (327, 780, 353, "≤ 1"),
      (31, 800, 90, "η2 + 0,8·η1 = η2 + 0,8·η1"), (184, 800, 330, "= 119,6/322,2 + 0,8 × 46,32 × 10³/(388,7 × 235/1)"),
      (327, 800, 353, "= 0,4319")), [("forme", "0,4319")]),
    ("la même ligne de somme écrite sans sa valeur (« ≤ 1,4 ») : rien",
     ([], (31, 800, 90, "η2 + 0,8·η1 = η2 + 0,8·η1"), (184, 800, 330, "= 119,6/322,2 + 0,8 × 46,32 × 10³/(388,7 × 235/1)"),
      (327, 800, 353, "≤ 1,4")), []),
    ("la même ligne sans son résultat (la note sans les taux) : rien", ([], *_ROW_ETA2[:2]), []),
    ("« 72·ε/η = 58,6 » (une limite) et « η = 1,2 » (le coefficient de l'âme) ne sont pas des rapports",
     ([], (31, 128, 300, "Âme : hw/tw = 46,9 ≤ 72·ε/η = 58,6 ; η = 1,2")), []),
    ("EXCUSE — « Cyy = 1,003 » (un coefficient nommé) égal à un taux : rien",
     ([1.003], (418, 128, 480, "Cyy = 1,003 · kyy = 1,211")), []),
    ("EXCUSE — le résultat de la rangée de Cyy, « = 1,003 », posé seul deux lignes sous la formule",
     ([1.003], *_ROW_CYY), []),
    ("EXCUSE — « … · Cyy ⏎ = 1,003 · Czy = … », un renvoi que la fin de ligne coupe",
     ([1.003], (418, 500, 600, "λ̄0 = 0,4871 · aLT = 0,9895 · Cyy"), (418.2, 509.4, 560, "= 1,003 · Czy = 0,9329 (§ 15)")),
     []),
    ("EXCUSE — B′z = 0,1499, et sa reprise dans la substitution de φz « √(0,7116² − 0,1499) »",
     ([0.1499], *_ROW_BZ), []),
    ("EXCUSE — les composantes d'un vecteur unitaire « n = (0,7071 ; 0 ; 0,7071) », et leur reprise en facteur",
     ([0.7071], _VECTEUR, *_PROJ), []),
    # (lot DH, étape 4, P8 — la LIGNE LOGIQUE, décision D5 a : le contrôle SUIT) la ligne lue commence par la valeur, mais
    # la ligne d'avant finit par « × » : lue avec elle, la valeur est un FACTEUR — avant D5, une faute
    ("… sans le vecteur dans la note, « 247,9 × ⏎ 0,7071)/6 » : un facteur, lu avec la ligne d'avant (D5)",
     ([0.7071], *_PROJ), []),
    ("« max(0,7071 ; 0,3) » n'est pas un vecteur (une fonction)",
     ([0.7071], (31, 100, 200, "β = max(0,7071 ; 0,3)")), [("valeur", "0,7071")]),
    ("un RAPPORT n'est jamais excusé : « n = … = 0,218 » et sa reprise « 151 × (1 − 0,218) »",
     ([0.218], *_ROW_N, (31, 209.4, 120, "MN,y,Rd = Mpl,y,Rd·(1 − n)/(1 − 0,5·a)"),
      (184, 209.4, 330, "= 151 × (1 − 0,218)/(1 − 0,5 × 0,2316)")), [("valeur", "0,218"), ("valeur", "0,218")]),
    ("une fin « Σ = 1,003 » reste une faute dans une note où Cyy vaut aussi 1,003 (la valeur et la forme)",
     ([1.003], (418, 128, 480, "Cyy = 1,003 · kyy = 1,211"), (184, 100, 262, "sollicitant : Σ = 1,003"),
      (324, 100, 386, "résistant : limite = 1")), [("valeur", "1,003")]),
]
# (lot DH, étape 4, P8 — décisions D3 a, D4 a, D5 a) la liste FERMÉE des coefficients (plus d'initiale), l'EN-TÊTE de
# colonne d'un tableau, la LIGNE LOGIQUE, les EXCEPTIONS NOMMÉES de la forme (le genre compte)
_COL_RHO = ((517, 400.6, 524.8, "ρ ="), (469.4, 408.7, 524.6, "(bras + Δy)/(YH + Δy)"), (504.9, 429.0, 524.6, "0,7515"))
_ETA1_SCI = ((31, 600, 165, "η1 = ((n1 − 1)·p1 − n1·d0/2)/ℓ"), (184, 600, 300, "= ((3 − 1) × 70 − 3 × 22/2)/108"),
             (327, 600, 353, "= 0,6729"))
CAS_FORME += [
    ("(D3) EXCUSE — la case « 0,7515 » de la colonne « ρ = » d'un tableau (son EN-TÊTE la nomme)", ([0.7515], *_COL_RHO), []),
    ("(D3) … la même case sous l'en-tête « Σ = » reste une faute", ([0.7515], (517, 400.6, 524.8, "Σ ="),
                                                                 *_COL_RHO[1:]), [("valeur", "0,7515")]),
    ("(D3) « Cu = 0,7400 » : une initiale n'excuse plus", ([0.74], (418, 128, 480, "Cu = 0,7400")), [("valeur", "0,7400")]),
    ("(D3) « kη = 0,7400 » : une initiale n'excuse plus", ([0.74], (418, 128, 480, "kη = 0,7400")), [("valeur", "0,7400")]),
    ("(D3) EXCUSE — « αb,ver = 0,5303 » (la liste fermée)", ([0.5303], (418, 128, 480, "αb,ver = 0,5303")), []),
    ("(D5) EXCUSE — « p1/(3·d0) − » ⏎ « 0,25 » : la constante d'une formule, lue avec la ligne d'avant",
     ([0.25], (184, 100, 260, "= min(1 ; 70/(3 × 22) −"), (184, 109.4, 200, "0,25 ; 800/360 ; 1)")), []),
    ("(D5) « Σ = » ⏎ « 0,7412 » reste une faute (« = » n'est pas un signe binaire)",
     ([0.7412], (184, 100, 200, "Σ ="), (184, 109.4, 210, "0,7412")), [("valeur", "0,7412")]),
]
CAS_GENRE = [
    ("(D4) EXCEPTION NOMMÉE — η1 géométrique de l'âme du poteau (SCI) dans les assemblages", "assemblages", ([], *_ETA1_SCI),
     []),
    ("(D4) … le même η1 hors des assemblages : la forme le lit", "profil", ([], *_ETA1_SCI), [("forme", "0,6729")]),
    ("(D4) EXCEPTION NOMMÉE — « (η1 = 0,7) », l'adhérence de la crosse, dans les assemblages", "assemblages",
     ([], (31, 128, 300, "Tiges : adhérence de la crosse (η1 = 0,7)")), []),
    ("(D4) … « (η1 = 0,7) » hors des assemblages : la forme le lit", "cornière",
     ([], (31, 128, 300, "Tiges : adhérence de la crosse (η1 = 0,7)")), [("forme", "0,7")]),
    ("(D4) une autre ligne η des assemblages n'est pas excusée : « η2 = FEd/FRd = … = 0,3712 »", "assemblages",
     ([], *_ROW_ETA2), [("forme", "0,3712")]),
    # (lot DH, étape 4, Traitement — constat de relecture « gardes » 5) l'exception excuse la valeur de SON symbole, jamais
    # la ligne entière : un vrai rapport sur la ligne de l'exception reste une faute
    ("(Traitement) « (η1 = 0,7) · η2 = 0,74 » sur une ligne des assemblages : η1 excusé, η2 en faute", "assemblages",
     ([], (31, 128, 400, "Tiges : adhérence de la crosse (η1 = 0,7) · η2 = 0,74")), [("forme", "0,74")]),
    ("(Traitement) « η1 = hp/dc = 0,47 ; η2 = 0,74 » : η1 excusé, η2 en faute", "assemblages",
     ([], (31, 600, 400, "η1 = hp/dc = 0,47 ; η2 = 0,74")), [("forme", "0,74")]),
    # (constat « gardes » 6) la remontée vers l'en-tête d'une colonne s'arrête au tableau d'au-dessus : une colonne « η »
    # (en-tête sans « = ») posée sous un tableau « ρ = » n'hérite pas de l'excuse de ρ
    ("(Traitement) une colonne « η » sous un tableau « ρ = » (même x) : sa case égale à un taux reste une faute", "corniere",
     ([0.74], (517, 400.6, 524.8, "ρ ="), (504.9, 409.0, 524.6, "0,6012"), (504.9, 418.0, 524.6, "0,7515"),
      (512, 440.0, 518, "η"), (504.9, 450.0, 524.6, "0,7400")), [("valeur", "0,7400")]),
]
for nom_, (etas_, *lignes_), att_ in CAS_FORME:
    vu_ = _jugees(etas_, *lignes_)
    chk(f"la règle : {nom_} → {att_ or 'aucune faute'}", vu_ == att_, vu_)
for nom_, genre_, (etas_, *lignes_), att_ in CAS_GENRE:
    vu_ = _jugees(etas_, *lignes_, genre=genre_)
    chk(f"la règle : {nom_} → {att_ or 'aucune faute'}", vu_ == att_, vu_)
chk("chaque EXCEPTION NOMMÉE de la forme dit son genre, son chapitre, son symbole, sa formule et sa raison",
    all(len(x) == 5 and all(str(v).strip() for v in x) for x in JS.EXCEPTIONS_FORME), JS.EXCEPTIONS_FORME)
_pd = {"n": 1, "w": 1190.55, "h": 841.89, "etiquettes": [{"zone": "dessin"}, {"zone": "calcul"}],
       "lignes": [(811, 164, 829, 8.0, "1,306", [0], (1.0, 0.0)), (811, 300, 829, 8.0, "1,306", [1], (1.0, 0.0))]}
_vd = [(ln[4], ln[5]) for ln, _mo, _a, _b in JS.valeurs_page(_pd, True, [1.306], True)]
chk("la règle : EXCUSE — « 1,306 » seul dans un DESSIN (le cisaillement d'un diagramme) : rien ; le même nombre seul "
    "hors d'un dessin reste une faute", _vd == [("1,306", [1])], _vd)


def _doc(genre, sans):
    return type("D", (), {"meta": {"genre": genre, "sans": sans}})()


# (lot DH, étape 4, P8 — le contrôle SUIT : « assemblages » est sorti de la liste, K2.5) un genre de la liste n'est pas jugé
# par la forme — la règle jouée sur une liste d'essai, la liste versée remise ensuite
_liste_versee = dict(JS.PAS_ENCORE_PAR_LA_FORME)
JS.PAS_ENCORE_PAR_LA_FORME.clear()
JS.PAS_ENCORE_PAR_LA_FORME.update({"essai": "un genre d'essai"})
chk("la forme ne juge que les notes sans les taux des genres hors de la liste : un genre de la liste non, le profil et "
    "les assemblages oui (sortis le 19/12/2026)",
    JS.par_la_forme(_doc("essai", True)) is False and JS.par_la_forme(_doc("profil", True)) is True
    and JS.par_la_forme(_doc("assemblages", True)) is True and JS.par_la_forme(_doc("profil", False)) is False)
JS.PAS_ENCORE_PAR_LA_FORME.clear()
JS.PAS_ENCORE_PAR_LA_FORME.update(_liste_versee)


def _liste_au_plus_bas():
    """Les genres de ``PAS_ENCORE_PAR_LA_FORME`` au PLUS BAS qu'elle a atteint (git) : l'INTERSECTION de la liste dans
    chaque version versée de ``juge_sans_taux.py`` depuis le commit qui l'a créée — un genre sorti n'y rentre plus
    (constat de relecture du 18/12/2026 : comparée à sa seule création, la liste laissait remettre un genre sorti) ; None :
    pas encore versée. (Lot DH, étape 4, Traitement — constat de relecture « gardes » 8 b) Une version versée ILLISIBLE
    (la liste réécrite « dict(…) », un fichier qui ne se lit plus) n'est jamais « pas encore versée » : ``ILLISIBLE`` le
    dit, et le cliquet rougit — avant, il se taisait (il n'imprimait que « pas versée »)."""
    import ast
    import subprocess
    from outils_gardes import registre as RGG
    rel = "tests/outils_notes/juge_sans_taux.py"
    try:
        p = subprocess.run(["git", "log", "--reverse", "--format=%H", "-S", "PAS_ENCORE_PAR_LA_FORME = {", "--", rel],
                           cwd=RACINE, capture_output=True, text=True, timeout=30)
        h = [x for x in p.stdout.split() if x.strip()]
        if p.returncode != 0 or not h:
            return None
        bas = None
        for texte in RGG.versions(rel, depuis=h[0]) or []:
            for n in ast.parse(texte).body:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PAS_ENCORE_PAR_LA_FORME"
                                                     for t in n.targets):
                    x = set(ast.literal_eval(n.value))
                    bas = x if bas is None else bas & x
        return bas
    except (ValueError, SyntaxError) as e:
        ILLISIBLE.append(f"{type(e).__name__} : {e}")
        return None
    except (OSError, subprocess.SubprocessError):
        return None


ILLISIBLE = []
_orig = _liste_au_plus_bas()
chk("l'histoire du cliquet est LISIBLE : chaque version versée de la liste est un dictionnaire littéral (une version "
    "illisible ne fait pas taire le cliquet)", not ILLISIBLE, ILLISIBLE)
# témoin : une version versée ILLISIBLE (« dict(…) ») est vue — l'histoire remplacée le temps du contrôle
from outils_gardes import registre as _RGG  # noqa: E402
_vraies_versions = _RGG.versions
_RGG.versions = lambda rel, depuis=None: ["PAS_ENCORE_PAR_LA_FORME = dict(soudures='une raison')\n"]
_n_ill = len(ILLISIBLE)
try:
    _liste_au_plus_bas()
finally:
    _RGG.versions = _vraies_versions
_temoin_ill = ILLISIBLE[_n_ill:]
del ILLISIBLE[_n_ill:]
chk("… et une version illisible (« PAS_ENCORE_PAR_LA_FORME = dict(…) ») est VUE (témoin : l'histoire remplacée)",
    bool(_temoin_ill), _temoin_ill)
if _orig is None:
    print("        (la liste des genres que la forme ne juge pas encore n'est pas versée : le cliquet attend son commit)")
else:
    _grandi = sorted(set(JS.PAS_ENCORE_PAR_LA_FORME) - _orig)
    chk(f"LE CLIQUET : la liste des genres que la forme ne juge pas encore n'a pas grandi au-dessus du plus bas versé (git : "
        f"{sorted(_orig)} → {sorted(JS.PAS_ENCORE_PAR_LA_FORME)})", not _grandi, _grandi)
    chk("… et le contrôle rougit sur une liste qui grandit (mutation : « soudures » ajoutées)",
        sorted((set(JS.PAS_ENCORE_PAR_LA_FORME) | {"soudures"}) - _orig) == ["soudures"])
chk("chaque genre de la liste dit sa raison", all(str(v).strip() for v in JS.PAS_ENCORE_PAR_LA_FORME.values()),
    JS.PAS_ENCORE_PAR_LA_FORME)

JS.TROUVEES_PAS_ENCORE.clear()
actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
G.controler_identite(chk, JS, True, m)
if m.get("partiel"):
    print(f"        (la forme trouverait, dans les genres qu'elle ne juge pas encore : {dict(JS.TROUVEES_PAS_ENCORE)})")
else:
    _vides = sorted(g for g in JS.PAS_ENCORE_PAR_LA_FORME if not JS.TROUVEES_PAS_ENCORE.get(g))
    chk(f"LE CLIQUET : chaque genre de la liste a encore des rapports que la forme trouverait "
        f"({dict(JS.TROUVEES_PAS_ENCORE)}) — un genre où elle ne trouve plus rien sort de la liste", not _vides, _vides)
chk(f"aucun texte hors de propos hors du registre ({len(actuelles)} valeurs fautives, {len(registre)} entrées au "
    "registre)", not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre, sortes=m.get("sortes"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
