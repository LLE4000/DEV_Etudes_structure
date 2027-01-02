# -*- coding: utf-8 -*-
"""La note A3 paysage du PIED DE POTEAU (platine sur béton) — le générateur de sa note au gabarit A3 des notes acier
(``generer_note(R, infos, chemin)``), pour ses DEUX modes : la vérification complète (``moteur.py``) et le calcul
manuel de la platine (``manuel/moteur.py``), choisi par ``R.mode`` (``type_de``). Le document l'appelle
(``acier/assemblages/note_a3.py`` : ``generateur``).

Ce fichier ne fait que NOMMER ce que la note A3 lit de chaque mode : son développement (``developpement.py``,
``manuel/developpement.py``, écrits par le moteur), son chapitre de données (``developpement_appui.py``), sa synthèse, ses schémas (la colonne du
dessin montre la vue en plan
— la répartition — et la coupe A-A ; la coupe B-B reste au plan de principe), sa notation, de son ``note.py`` le bandeau, les
segments des hypothèses et le plan de principe ; sa conclusion (``verdict``, ``verdict_manuel``) : le verdict et les
réserves ouvertes (``note_a3_verdict``)."""
from acier.formats import F
from acier.assemblages import note_a3 as A3
from acier.assemblages import note_a3_mots as MOTS
from acier.assemblages.schemas_peintre import peindre
from . import developpement, schemas, synthese
from .developpement_appui import chapitre
from .note import Note, PlanPrincipePB, TITRE, segments_hypotheses
from .notation import ref_courte, LEGENDE_REFERENCES, NOTATIONS, NOTATIONS_MANUEL
from .manuel import developpement as developpement_manuel
from .manuel import note as note_manuel, schemas as schemas_manuel, synthese as synthese_manuel
from acier.assemblages import ed_saisi as ES

VUES = (("Vue en plan", "plan"), ("Coupe A-A", "coupe_aa"))


def titre_groupe(R, g):
    """Le béton d'ancrage hors du périmètre EN 1993-1-8 : « information, hors verdict » (``synthese.titre_table``)."""
    return g + " — information, hors verdict" if g == "Ancrages" and R.get("perim_ec3") else g


# la conclusion du pied de poteau (le verdict et les réserves ouvertes, ``note_a3_verdict``) : son statut et ses normes,
# le béton d'ancrage hors du verdict quand il est donné en information — sans hypothèse (« γM0 : ANB belge ; αcc »)
BETON_HORS_VERDICT = "Béton d'ancrage (EN 1992-4) donné en information, hors verdict."


def verdict(R):
    """La vérification complète : (phrase, réserves de plus)."""
    statut = "PIED DE POTEAU VÉRIFIÉ" if R.verified else "PIED DE POTEAU NON VÉRIFIÉ"
    if R.verified and R.get("a_verifier"):
        return ("PIED DE POTEAU À VÉRIFIER : " + R.a_verifier + " ; vérifié à l'ELU selon EN 1993-1-8 §6.2.5 et §6.2.8 "
                "pour le reste.", [(BETON_HORS_VERDICT, False)] if R.perim_ec3 else [])
    if R.perim_ec3:
        return statut + " à l'ELU selon EN 1993-1-8 §6.2.5 et §6.2.8.", [(BETON_HORS_VERDICT, False)]
    return statut + " à l'ELU selon EN 1993-1-8 §6.2.8, EN 1992-1-1 §6.7 et EN 1992-4.", []


def verdict_manuel(R):
    """Le calcul manuel de la platine : (phrase, réserves de plus) — l'épaisseur requise et le critère retenu ; les
    tiges et l'appui donnés en information, le béton d'ancrage à justifier à part."""
    P = R.plaque
    req = "∞" if P["t_req"] == float("inf") else F(P["t_req"], 1)
    selon = ("Von Mises ≤ fy/γM0 (critère élastique), EN 1993-1-8 §6.2.5 (bande comprimée)" if R.elastique
             else "EN 1993-1-8 §6.2.4 (tronçons en T), §6.2.5 (bande comprimée)")
    a_verif = bool(R.verified and R.get("a_verifier"))
    tete = ("PLATINE À VÉRIFIER — " + R.a_verifier + " — " if a_verif
            else ("PLATINE VÉRIFIÉE" if R.verified else "PLATINE NON VÉRIFIÉE") + " (calcul manuel) : ")
    return (tete + "épaisseur requise " + req + " mm" + (" ≤ " if R.verified else " > ") + "tp = " + ES.saisie(R.u.tp_u, 0)
            + " mm, selon " + selon + " et Tableau 3.4.",
            [("Tiges (acier) et appui : en information.", False),
             ("Béton d'ancrage non vérifié ici, à justifier à part.", False)])


TYPE = A3.Type(cle="platine_beton", titre=TITRE, note=Note, plan=PlanPrincipePB, developpement=developpement,
               synthese=synthese, schemas=schemas, ref=ref_courte, hypotheses=MOTS.hypotheses(segments_hypotheses),
               legende=LEGENDE_REFERENCES, notations=NOTATIONS, peindre=peindre, vues=VUES, donnees=chapitre, titre_groupe=titre_groupe,
               verdict=verdict)

TYPE_MANUEL = A3.Type(cle="platine_beton", titre=note_manuel.TITRE, note=note_manuel.Note,
                      plan=note_manuel.PlanPrincipeMan, developpement=developpement_manuel, synthese=synthese_manuel,
                      schemas=schemas_manuel, ref=ref_courte, hypotheses=MOTS.hypotheses(note_manuel.segments_hypotheses),
                      legende=LEGENDE_REFERENCES, notations=NOTATIONS_MANUEL, peindre=peindre, vues=VUES, donnees=chapitre,
                      verdict=verdict_manuel)


def type_de(R):
    """La description du mode de ``R`` : le calcul manuel (``R.mode`` « manuel ») ou la vérification complète."""
    return TYPE_MANUEL if getattr(R, "mode", "") == "manuel" else TYPE


def generer_note(R, infos=None, chemin=None):
    """La note A3 (bytes) : pages de calcul, puis le plan de principe. ``dernier_rendu`` garde ce qui a été imprimé."""
    global dernier_rendu, derniers_avertissements
    octets, dernier_rendu = A3.generer(type_de(R), R, infos, chemin)
    derniers_avertissements = dernier_rendu.avertissements
    return octets


dernier_rendu = None
derniers_avertissements = []
