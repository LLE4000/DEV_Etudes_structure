# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE du TEXTE HORS DE PROPOS dans les notes (lot DH, correction G1 du 16/12/2026 ; classe 2 de la
demande du 15/12/2026).

Sur les lignes du PDF rendu de chaque note du corpus (``tests/outils_notes/corpus.py``), le juge
``tests/outils_notes/juge_sans_taux.py`` :
- dans une note SANS les taux : ni « % », ni « taux », ni « attention », ni « dès N », ni « à l'entier » — et, PAR
  VALEUR, aucun nombre égal (à 0,001 près) à un taux η de la même note rendue AVEC les taux : la seule garde qui voit
  « Σ = 0,74 » (ces entrées-là sont « en attente de Q2 ») ;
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

actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
G.controler_identite(chk, JS, True, m)
chk(f"aucun texte hors de propos hors du registre ({len(actuelles)} valeurs fautives, {len(registre)} entrées au "
    "registre)", not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre, sortes=m.get("sortes"))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
