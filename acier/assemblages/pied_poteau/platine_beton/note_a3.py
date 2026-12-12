# -*- coding: utf-8 -*-
"""La note A3 paysage du PIED DE POTEAU (platine sur béton) — le générateur de sa note au gabarit A3 des notes acier,
à la signature de la note A4 (``generer_note(R, infos, chemin)``), pour ses DEUX modes : la vérification complète
(``moteur.py``) et le calcul manuel de la platine (``manuel/moteur.py``), choisi comme la note A4 le fait (``R.mode``).
Le document ne l'appelle pas encore (``acier/assemblages/note_a3.py`` : ``TYPES``).

Ce fichier ne fait que NOMMER ce que la note A3 lit de chaque mode : son développement (``developpement.py``,
``manuel/developpement.py``, écrits par le moteur), sa synthèse, ses schémas (la colonne du dessin montre la vue en plan
— la répartition — et la coupe A-A ; la coupe B-B reste au plan de principe), sa notation, de sa note A4 le bandeau, la
conclusion, les hypothèses et le plan de principe."""
from acier.assemblages import note_a3 as A3
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import peindre
from . import developpement, schemas, synthese
from .note import Note, PlanPrincipePB, TITRE, lignes_hypotheses
from .notation import ref_courte, LEGENDE_REFERENCES, NOTATIONS, NOTATIONS_MANUEL
from .manuel import developpement as developpement_manuel
from .manuel import note as note_manuel, schemas as schemas_manuel, synthese as synthese_manuel

VUES = (("Vue en plan", "plan"), ("Coupe A-A", "coupe_aa"))


def titre_groupe(R, g):
    """Le béton d'ancrage hors du périmètre EN 1993-1-8 : « information, hors verdict » (``synthese.titre_table``)."""
    return g + " — information, hors verdict" if g == "Ancrages" and R.get("perim_ec3") else g


TYPE = A3.Type(cle="platine_beton", titre=TITRE, note=Note, plan=PlanPrincipePB, developpement=developpement,
               synthese=synthese, schemas=schemas, ref=ref_courte, hypotheses=lignes_hypotheses,
               legende=LEGENDE_REFERENCES, notations=NOTATIONS, peindre=peindre, vues=VUES, titre_groupe=titre_groupe)

TYPE_MANUEL = A3.Type(cle="platine_beton", titre=note_manuel.TITRE, note=note_manuel.Note,
                      plan=note_manuel.PlanPrincipeMan, developpement=developpement_manuel, synthese=synthese_manuel,
                      schemas=schemas_manuel, ref=ref_courte, hypotheses=note_manuel.lignes_hypotheses,
                      legende=LEGENDE_REFERENCES, notations=NOTATIONS_MANUEL, peindre=peindre, vues=VUES)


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
