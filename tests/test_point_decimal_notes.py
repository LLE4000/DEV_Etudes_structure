# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE du POINT DÉCIMAL dans les notes (lot DH, correction G1 du 16/12/2026 ; classe 4 de la demande
du 15/12/2026).

Elle LIT LE PDF RENDU de chaque note du corpus (``tests/outils_notes/corpus.py``) — la récidive de PL-E14 (« γQ =
1.5 » du plancher, déclaré corrigé le 28/11/2026) venait d'un test qui vérifiait le convertisseur sur une phrase
recopiée, sans lire la note. Tout « chiffres.chiffres » que l'œil lit comme un nombre est une faute, hors des
MARQUEURS de la RÈGLE UNIQUE du point, ``tests/outils_gardes/regle_point.py`` — la même que celle de l'écran, du routeur
et du moteur (``tests/test_point_decimal.py``) : le juge des notes (``tests/outils_notes/juge_point.py``) l'importe et ne
garde que ce qui est propre au PDF (la ligne lue, le cartouche masqué). Ses CAS sont rejoués ici, ligne par ligne, par la
fonction même qui juge une note (lot DH, étape 2, 17/12/2026 : avant, le juge avait ses propres marqueurs, et les deux
règles divergeaient).

L'IDENTITÉ D'UNE FAUTE (lot DH, étape 3, P0 — décision D8 b du 17/12/2026). Une faute par NOMBRE fautif, identifiée par
(document, motif, CONTEXTE) : le contexte du nombre dans le TEXTE ENTIER auquel il appartient (le texte d'un repli
recollé, ou le texte posé d'un seul tenant : ``tests/outils_notes/texte_entier.py``), en mots, chiffres masqués — les
mots de la règle unique (``regle_point.identite`` : quatre mots avant, trois après, ceux de la garde du point du moteur ;
une désignation de profilé « 114.3x6.3 » y a une seule identité, K4.7). Pourquoi : avant, une faute était identifiée par
le texte de sa LIGNE lue ; un repli qui déplaçait un mot la RENOMMAIT (nouvelle et disparue à la fois) sans qu'aucune
faute ne change — la vérification du plan de l'étape 3 en a mesuré 285 sur 467 notes re-rendues, toutes d'autres
corrections — et une ligne lue peut joindre deux colonnes. Ce qui est JUGÉ n'a pas changé : les mêmes nombres sont fautifs
(preuve : docs/site/mesures/2026-12-18_identite_fautes_notes.md, le même multiensemble (document, nombre) que l'ancien
juge sur le même corpus complet). Le motif est celui de CHAQUE nombre (« référence écrite au point sans son marqueur »
quand il a la forme d'une référence, « nombre écrit au point décimal » sinon) et sa correction ne dépend plus des
voisins de ligne : un nombre pris dans une désignation de profilé → K4.7, les autres selon le module de la note.
Contrôles PERMANENTS, sans corpus (``gardes.controler_identite``) : un même document d'essai rendu à deux largeurs donne
les mêmes clés de fautes, ses lignes lues changent, et la ligne lue prise pour identité les changerait ; au corpus, aucune
faute n'est identifiée par la ligne lue. Mutations jouées le 18/12/2026 dans une copie détachée (corpus partiel : notes du
garde-corps, du plancher, notes A3 du choix de profilé, 215 documents) : ``Doc.wrap`` et ``riche.envelopper`` repliés à
80 % de la largeur → AUCUNE faute nouvelle (529 nombres, tous au registre ; la ligne lue prise pour identité en aurait
renommé 106), une seule « à retirer » : « 6.1(1) » que sa norme rejoint sur la même ligne n'est plus une faute — ce que la
règle JUGE lit encore la ligne (un renvoi après une norme) ; la garde des coupures rougit ; un nombre au point ajouté
dans un texte déjà fautif → ROUGE (21 nombres nouveaux, aucune autre faute renommée) ; la ligne lue reprise pour identité
→ ROUGE (le contrôle « deux largeurs », et, repliée à 80 % avec un registre d'essai écrit à 100 %, nouvelles et
disparues).

Le REGISTRE (``tests/donnees/registres/point_decimal_notes.json``) a été RECRÉÉ par son outil sur le corpus complet
(lot DH, étape 3, P0 : retiré puis recréé, seule recréation de l'étape) ; « le registre ne grandit pas » compte depuis
cette recréation. Chaque entrée porte la correction qui la retirera (K4.1 soudures, K4.2 plancher, K4.3 fondations de
grue, K4.4 garde-corps, K4.6 note SAF, K4.7 désignations des profilés) et « lu », son contexte tel quel, pour la
retrouver. La garde ROUGIT sur une faute absente du registre ET sur une entrée qui ne se reproduit plus.

Mesuré le 16/12/2026 (registre vidé, la garde rougit sur 38a8e33) : 5 230 lignes dans 866 documents — 3 877 nombres
(soudures : 18 nombres dans 6 notes ; plancher : 27 notes sur 27) et 1 353 références écrites sans leur marqueur
(« (6.61) », « (4.1) », « 6.1(1) » : « hors plan »). Mutation jouée dans une copie : le point d'écriture écrit
« 12.5 » → ROUGE (3 242 lignes, notes propres).

LA RÈGLE UNIQUE, mesurée le 17/12/2026 (lot DH, étape 2) sur TOUTES les lignes du corpus de H1 (85 021 lignes qui portent
un point, 2 879 documents ; l'ancien juge y redonnait le registre exactement) : (a) le registre rejugé — 1 352 des
1 353 références sont excusées (des numéros d'expression nommés, des renvois après une norme : elles quittent le registre
au Traitement, sur le corpus complet), « 6.1(1)) » reste (en tête de ligne, coupée de son « EN 1993-1-5, » : motif
inchangé), les 3 905 « nombre » restent (motif inchangé) ; (b) l'autre sens — AUCUN nombre que l'ancien juge excusait
n'est vu par la règle unique (aucune liste après « fig. » ou « § » jusqu'à une unité, aucun « 4.3N » seul, aucun nombre
collé à une lettre grecque dans les notes de H1). Les 64 étiquettes « 1.1 », « 2.1 (trou) » de la Bibliothèque des
sections (annexe A2, colonne « arête » : contour.arête) sont une numérotation, mais sa place n'est pas sur sa ligne (la
cellule est lue seule) : la règle ne peut l'excuser sans excuser un nombre seul dans sa cellule (« 569.6 » des
fondations de grue) ; elles restent des fautes, « hors plan ». Mutations jouées dans une copie : une excuse privée du
juge (une liste après « fig. ») → ROUGE ; une liste de cas à lui → ROUGE ; « 6.61 » retiré des numéros nommés → ROUGE
ici et dans tests/test_point_decimal.py ; le motif d'une ligne non classé → ROUGE (« 6.1(1)) » devient un « nombre »).

DES MOTIFS D'ÉCRITURE DE PLUS, un par classe trouvée, chacun mesuré au corpus avant d'entrer : une relation que ses
nombres contredisent, une valeur non écrite (étape 4) ; un symbole à indice imprimé avec son tiret bas, « M_x », « k_mod »
(lot DH, étape 5, S3 point 5) ; un signe moins écrit au trait d'union, « -2,5 » (S3 point 2, la règle unique de l'écran et
des notes) ; les NOMBRES CALCULÉS à trop peu ou trop de chiffres, ou sans leurs milliers (S3 points 7, 7 bis et 10 :
``tests/outils_notes/juge_nombres.py`` — « M = 0,07 kN·m » pour 0,0675 ; « 95,0018 limite » ; « 1057,8 kN »).

    /usr/bin/python3.12 tests/test_point_decimal_notes.py   (suite lente : le corpus, généré une fois par état du code)
"""
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import gardes as G  # noqa: E402

NOM = "point_decimal_notes"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1500]}]" if info and not cond else ""))


# la règle elle-même (ses cas) et la lecture EN TRAVERS (une cote, une étiquette tournée : constat du 16/12/2026)
from outils_gardes import regle_point as RP  # noqa: E402
from outils_notes import juge_nombres as JN  # noqa: E402
from outils_notes import juge_point as JP  # noqa: E402

chk("le juge des notes lit la RÈGLE UNIQUE du point (tests/outils_gardes/regle_point.py) et ses cas, pas une liste à lui",
    JP.RP is RP and JP.CAS is RP.CAS)
for t_, att_ in RP.CAS:
    vu_ = JP.regle(t_)
    chk(f"la règle : « {t_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)
_lec = G.page_essai()
_vus = {f[3]["ligne"]: f[3]["nombre"] for f in JP.fautes(G._DocEssai(_lec))}
chk("la lecture EN TRAVERS : « e = 1.5 m » tourné de 90° et « 569.6 » tourné de −90° sont lus, comme le témoin couché",
    _vus.get("taux 85 % et e = 1.5 m") == "1.5" and _vus.get("cote 569.6 mm") == "569.6"
    and "témoin couché : marge 85 % et f = 2.5 m" in _vus, _vus)
chk("l'identité d'une faute est celle de la règle unique : les mots autour du nombre, chiffres masqués "
    "(regle_point.identite), une par nombre", sorted(f[1] for f in JP.fautes(G._DocEssai(_lec))) ==
    sorted(["% et e = ⟦#.#⟧ m", "cote ⟦#.#⟧ mm", "% et f = ⟦#.#⟧ m"]),
    sorted(f[1] for f in JP.fautes(G._DocEssai(_lec))))

# (lot DH, étape 4, Traitement du 22/12/2026) les deux motifs de plus du juge, lus sur chaque ligne de chaque note : une
# RELATION que ses nombres contredisent — la règle UNIQUE des relations (tests/outils_gardes/regle_relation.py), celle de
# la garde de l'écran (tests/test_relations_ecrites.py), ses cas rejoués ici aussi —, une VALEUR NON ÉCRITE d'un langage
# (« None », « nan »…) ; une page faite à la main les montre, et la même page écrite juste n'en donne aucun. (Le signe
# moins au trait d'union : entré à l'étape 5, plus bas.)
from outils_gardes import regle_relation as RR  # noqa: E402
from outils_gardes import regle_signe as RS  # noqa: E402

chk("le juge des notes lit la RÈGLE UNIQUE des relations (tests/outils_gardes/regle_relation.py), celle de l'écran",
    JP.RR is RR)
_ec = [(t_, [x_[2] for x_ in RR.fausses(t_)], a_) for t_, a_ in RR.CAS if [x_[2] for x_ in RR.fausses(t_)] != a_]
chk(f"la règle des relations lit ses {len(RR.CAS)} cas comme écrit (relation fausse ou non, forme exclue)", not _ec, _ec)
_ec = [(t_, [x_[2] for x_ in RR.non_ecrites(t_)], a_) for t_, a_ in RR.CAS_NON_ECRITES
       if [x_[2] for x_ in RR.non_ecrites(t_)] != a_]
chk(f"… et ses {len(RR.CAS_NON_ECRITES)} cas de valeur non écrite", not _ec, _ec)


def _page_main(*textes):
    """Une page lue faite à la main (A3 paysage) : une ligne couchée par texte, à 7,6 pt."""
    return [{"n": 1, "w": 1190.55, "h": 841.89, "etiquettes": [],
             "lignes": [(31, 100 + 20 * k, 400, 7.6, t, [], (1.0, 0.0)) for k, t in enumerate(textes)]}]


_fp = sorted((f[0], f[3]["nombre"].strip()) for f in JP.fautes(G._DocEssai(_page_main(
    "N Ed 937,43 ≤ N b,z,Rd 937,4 kN", "Cellule : None", "articulation à justifier : e1 du plat = 35 mm < 2d = 40 mm"))))
chk("les deux motifs de plus sont lus sur une page de note : « 937,43 ≤ 937,4 », « None » — pas « 35 mm < 2d » (le "
    "coefficient de d, pas un nombre)",
    _fp == sorted([(JP.MOTIF_RELATION, "937,43 ≤ N b,z,Rd 937,4 kN"), (JP.MOTIF_NON_ECRITE, "None")]), _fp)
_fp = JP.fautes(G._DocEssai(_page_main("N Ed 937,43 ≤ N b,z,Rd 937,44 kN", "Cellule : —")))
chk("… et la même page écrite juste n'en donne aucun", not _fp, _fp)

# (lot DH, étape 5, S3 point 5 — reliquat 40) la notation « lettre_indice » d'un moteur, imprimée telle quelle
CAS_INDICE = [
    ("direction (1,00 ; 0,00), M_x = 1,00 kNm", ["M_x"]),
    ("l = 500 mm, l_eff = 480 mm.", ["l_eff"]),
    ("γQ·M_max ≤ W_el·fy/γM0 ; k_mod de l'action", ["M_max", "W_el", "k_mod"]),
    ("Ant = 2·(b/2 − y − n_trous·d0)·tp", ["n_trous"]),
    ("λ̄_LT = 0,2 ; σ_adm = f_y/1,5 ; v_Rd,c", ["λ̄_LT", "σ_adm", "f_y", "v_Rd,c"]),
    ("Mz,G = +11,89 kNm · Leff = 480 mm · MRd", []),
    ("combinaison 1.35·G + 1.5·Q", []),
]
for t_, att_ in CAS_INDICE:
    vu_ = [x_[2].replace("\u0304", "̄") for x_ in JP.indices(t_)]
    chk(f"la règle : « {t_} » → {att_ or 'aucun symbole brut'}", vu_ == att_, vu_)
_fp = [f[3]["nombre"] for f in JP.fautes(G._DocEssai(_page_main("l_eff = 480 mm", "Leff = 480 mm")))]
chk("un symbole à indice écrit brut est lu sur une page de note (« l_eff »), le même en ligne (« Leff ») non", _fp == ["l_eff"], _fp)
# … et le relevé : un symbole COMPOSÉ par le kit (« $M_{Ed}$ », ``riche.auto``) n'a plus de tiret bas dans le PDF
_dr = G.document_symbole("M_Ed = γ_G·M_G ≤ W_el·f_y/γ_M0")
chk("un symbole que le kit compose (``riche.auto``) se lit sans tiret bas, le même texte posé brut le garde",
    not [f for f in JP.fautes(_dr[0]) if f[0] == JP.MOTIF_INDICE] and
    len([f for f in JP.fautes(_dr[1]) if f[0] == JP.MOTIF_INDICE]) == 6,
    ([f[3]["nombre"] for f in JP.fautes(_dr[0])], [f[3]["nombre"] for f in JP.fautes(_dr[1])]))

# … et un indice de plusieurs lettres garde ses accolades dans un segment composé (« $k_mod$ » s'imprimait « kₘod »)
_nus = {}
for dp_, dn_, fn_ in os.walk(RACINE):
    dn_[:] = [x_ for x_ in dn_ if x_ not in ("tests", "docs", "modules", "node_modules", "__pycache__") and not x_.startswith(".")]
    for f_ in fn_:
        if f_.endswith(".py") and ("note" in f_ or "/ndc_pdf" in dp_ or "/note_a3" in dp_):
            with open(os.path.join(dp_, f_), encoding="utf-8") as fh_:
                v_ = JP.indices_sans_accolades(fh_.read())
            if v_:
                _nus[os.path.relpath(os.path.join(dp_, f_), RACINE)] = v_
chk("aucun segment « $…$ » des notes n'écrit un indice de plusieurs lettres sans ses accolades (« $k_mod$ » se compose « kₘod »)",
    not _nus, _nus)
chk("mutation : « $k_mod$ » dans un source est vu, « $k_{mod}$ » et « $M_{Ed}$ » non",
    JP.indices_sans_accolades('a = "($k_mod$ = 0,8) et $k_{mod}$, $M_{Ed}$"') == ["$k_mod$"])
# … et, quel que soit le chemin du symbole jusqu'au kit (un segment, un symbole donné à une ligne : « m_Rd » de la note SAF), la
# PAGE le dit : la suite de l'indice posée sur la ligne
_dc = [[f[3]["nombre"] for f in JP.fautes(G.document_riche(s_)) if f[0] == JP.MOTIF_INDICE_COUPE]
       for s_ in ("$m_Rd$ = 35,1 kNm/m, $k_mod$ = 0,8", "$m_{Rd}$ = 35,1 kNm/m, $k_{mod}$ = 0,8 ; $e_x$, $f_{yk}$, $q_h$·L")]
chk("un indice de plusieurs lettres donné sans ses accolades se lit COUPÉ sur la page (« m[R]d », « k[m]od »), avec elles non",
    _dc == [["m[R]d", "k[m]od"], []], _dc)
# … et un symbole écrit À PLAT dans une note qui compose les siens (le verdict « m = 143,2 > mRd » de la SAF) ; dans une note A3,
# qui écrit tous ses symboles en ligne (« Fv,Ed »), ce n'en est pas une
_pl = []
for source_, genre_ in (("m = 143,2 > mRd = 97,3 ; As,néc = 1 110 ; dmin = 25,4 ; τ ≤ τadm,I", "saf"),
                        ("m = 143,2 > $m_{Rd}$ = 97,3 ; $A_{s,néc}$ = 1 110 ; $d_{min}$ = 25,4 ; τ ≤ $τ_{adm,I}$", "saf"),
                        ("VEd = 150 kN ≤ VRd = 488 kN", "assemblages")):
    d_ = G.document_riche(source_)
    d_.meta = dict(d_.meta, genre=genre_)
    _pl.append([f[3]["nombre"] for f in JP.fautes(d_) if f[0] == JP.MOTIF_PLAT])
chk("un symbole à plat est lu dans une note du kit (« mRd », « As,néc », « dmin », « τadm,I »), composé non ; une note A3 en ligne non plus",
    _pl == [["mRd", "As,néc", "dmin", "τadm,I"], [], []], _pl)

# (lot DH, étape 5, S3 point 2 — reliquat 57) le signe moins écrit au trait d'union : la règle unique de l'écran et des notes
for t_, n_ in RS.CAS:
    vu_ = JP.signes(G._DocEssai(_page_main(t_)), t_)
    chk(f"le signe moins : « {t_} » → {n_ or 'aucune faute'}", len(vu_) == n_, vu_)
_dk = G._DocEssai(_page_main("d u = 40 - 6,0 = 34,0 mm", "z = -2,64 MPa"))
_vus = [f[3]["nombre"] for f in JP.fautes(_dk) if f[0] == JP.MOTIF_SIGNE]
_dk.meta = dict(_dk.meta, genre="kit")
_kit = [f[3]["ligne"] for f in JP.fautes(_dk) if f[0] == JP.MOTIF_SIGNE]
chk("le signe moins est lu sur une page de note ; l'étalon du kit (« 40 - 6,0 », NOTE_DE_CALCUL.pdf) en est exclu par son nom, "
    "et lui seul", len(_vus) == 2 and _kit == ["z = -2,64 MPa"], (_vus, _kit))

# (lot DH, étape 5, S3 points 7, 7 bis et 10) les nombres CALCULÉS : ni un seul chiffre utile, ni les décimales d'une saisie, ni
# leurs milliers collés
for genre_, saisies_, lignes_, att_ in JN.CAS:
    d_ = G._DocEssai(_page_main(*lignes_))
    d_.meta, d_.saisies = dict(d_.meta, genre=genre_), JN.cles(saisies_)
    lx_ = JN.lieux(d_)
    vu_ = [(ln_[4][i_:j_], m_) for p_ in d_.lecture for ln_ in p_["lignes"] for i_, j_, m_ in lx_.get(id(ln_), [])]
    vu_ = [(re.sub(r"[\u202f\u00a0]", " ", n_), m_) for n_, m_ in vu_]
    chk(f"les nombres calculés, {genre_} : {' / '.join(lignes_)[:80]} → {[n_ for n_, _m in att_] or 'aucune faute'}", vu_ == att_, vu_)
# (27/12/2026, réunion de l'étape 5 — le juge se trompait, deux fois, au corpus entier)
# 1. le résultat d'une FORMULE du kit dans la note du garde-corps : exact à trois chiffres utiles, ses zéros ôtés
_df = G.document_formule(["M_p", "Z·m", "3,42 × 20,47/10^3"], "0,07 kN·m", "V = 0,675 kN, M = 0,07 kN·m (efforts de calcul)")
_vus = {}
for g_ in ("garde_corps", "cas", "dalle"):
    _df.meta = dict(_df.meta, genre=g_)
    _vus[g_] = sorted((f[3]["sorte"], f[3]["ligne"][:14]) for f in JP.fautes(_df) if f[0] == JN.MOTIF_PETITE)
chk("une petite valeur : le RÉSULTAT d'une formule du kit n'est pas jugé dans la note du garde-corps (« … = 0,07 kN·m » pour "
    "0,0700074, seule ou dans une note à plusieurs cas) — la phrase sous elle l'est toujours (« M = 0,07 kN·m »), et la formule "
    "aussi dans un autre genre",
    _vus["garde_corps"] == _vus["cas"] == [("texte posé", "V = 0,675 kN, ")] and len(_vus["dalle"]) == 2, _vus)
# 2. une balise TAPÉE dans un nom (« Note <b>/RDC » : des suites la tapent pour prouver qu'elle s'imprime telle quelle)
_dt = G._DocEssai(_page_main("Note <b>/RDC", "Dossier : Note <b>/RDC — indice A", "Résultat <b>12</b> kN"))
_sans = [f[3]["ligne"] for f in JP.fautes(_dt) if f[0] == JP.MOTIF_NON_ECRITE]
_dt.tapes = {"Note <b>/RDC"}
_avec = [f[3]["ligne"] for f in JP.fautes(_dt) if f[0] == JP.MOTIF_NON_ECRITE]
chk("une valeur non écrite : la balise d'un nom TAPÉ n'en est pas une là où la note répète ce nom (seul, ou dans une phrase) ; "
    "la même balise ailleurs (« Résultat <b>12</b> ») reste une faute, et sans nom tapé elles le sont toutes",
    len(_sans) == 4 and _avec == ["Résultat <b>12</b> kN", "Résultat <b>12</b> kN"], (_sans, _avec))
chk("les nombres calculés : chaque attente (PAS_ENCORE_NOMBRES) nomme un motif du juge, chaque écriture voulue dit sa raison",
    all(k_.split(" · ")[1] in JN.MOTIFS for k_ in (*JN.PAS_ENCORE_NOMBRES, *JN.PAS_ENCORE_MILLIERS)) and all(v_[2].strip() for v_ in JN.VOULUES))

JP.TROUVES_PAS_ENCORE.clear()
JN.TROUVES_PAS_ENCORE.clear()
actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
G.controler_cliquet(chk, "tests/outils_notes/juge_point.py", "PAS_ENCORE_INDICE", JP.PAS_ENCORE_INDICE, dict(JP.TROUVES_PAS_ENCORE),
                    m.get("partiel"))
for nom_, liste_ in (("PAS_ENCORE_NOMBRES", JN.PAS_ENCORE_NOMBRES), ("PAS_ENCORE_MILLIERS", JN.PAS_ENCORE_MILLIERS)):
    G.controler_cliquet(chk, "tests/outils_notes/juge_nombres.py", nom_, liste_,
                        {k_: n_ for k_, n_ in JN.TROUVES_PAS_ENCORE.items() if k_ in liste_}, m.get("partiel"))
G.controler_identite(chk, JP, None, m)
chk(f"aucun point décimal hors du registre ({len(actuelles)} nombres fautifs, {len(registre)} entrées au registre)",
    not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre, sortes=m.get("sortes"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
