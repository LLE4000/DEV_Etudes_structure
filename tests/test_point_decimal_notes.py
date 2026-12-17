# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE du POINT DÉCIMAL dans les notes (lot DH, correction G1 du 16/12/2026 ; classe 4 de la demande
du 15/12/2026).

Elle LIT LE PDF RENDU de chaque note du corpus (``tests/outils_notes/corpus.py``) — la récidive de PL-E14 (« γQ =
1.5 » du plancher, déclaré corrigé le 28/11/2026) venait d'un test qui vérifiait le convertisseur sur une phrase
recopiée, sans lire la note. Tout « chiffres.chiffres » que l'œil lit comme un nombre est une faute, hors des
MARQUEURS de la RÈGLE UNIQUE du point, ``tests/outils_gardes/regle_point.py`` — la même que celle de l'écran, du routeur
et du moteur (``tests/test_point_decimal.py``) : le juge des notes (``tests/outils_notes/juge_point.py``) l'importe et ne
garde que ce qui est propre au PDF (la ligne lue, le cartouche masqué, le motif d'une ligne fautive). Ses CAS sont rejoués
ici, ligne par ligne, par la fonction même qui juge une note (lot DH, étape 2, 17/12/2026 : avant, le juge avait ses
propres marqueurs, et les deux règles divergeaient).

Le REGISTRE (``tests/donnees/registres/point_decimal_notes.json``) garde les fautes du 38a8e33, chacune marquée de sa
correction (K4.1 soudures, K4.2 plancher, K4.3 fondations de grue, K4.4 garde-corps, K4.6 note SAF, K4.7 désignations
des profilés). La garde ROUGIT sur une faute absente du registre ET sur une entrée qui ne se reproduit plus.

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

    /usr/bin/python3.12 tests/test_point_decimal_notes.py   (suite lente : le corpus, généré une fois par état du code)
"""
import os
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
from outils_notes import juge_point as JP  # noqa: E402

chk("le juge des notes lit la RÈGLE UNIQUE du point (tests/outils_gardes/regle_point.py) et ses cas, pas une liste à lui",
    JP.RP is RP and JP.CAS is RP.CAS)
for t_, att_ in RP.CAS:
    vu_ = JP.regle(t_)
    chk(f"la règle : « {t_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)
_lec = G.page_essai()
_vus = {f[1]: f[3] for f in JP.fautes(G._DocEssai(_lec))}
chk("la lecture EN TRAVERS : « e = 1.5 m » tourné de 90° et « 569.6 » tourné de −90° sont lus, comme le témoin couché",
    _vus.get("taux 85 % et e = 1.5 m") == ("1.5",) and _vus.get("cote 569.6 mm") == ("569.6",)
    and "témoin couché : marge 85 % et f = 2.5 m" in _vus, _vus)

actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
chk(f"aucun point décimal hors du registre ({len(actuelles)} lignes fautives, {len(registre)} entrées au registre)",
    not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
