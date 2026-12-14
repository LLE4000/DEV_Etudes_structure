# -*- coding: utf-8 -*-
"""La note A3 paysage de la PLATINE D'ABOUT (poutre–poutre) — le générateur de sa note au gabarit A3 des notes acier,
à la signature de la note A4 (``generer_note(R, infos, chemin)``) : le document l'appelle
(``acier/assemblages/note_a3.py`` : ``TYPES``, lot NA3).

Ce fichier ne fait que NOMMER ce que la note A3 lit de ce type : son développement (``developpement.py``, écrit
par le moteur), sa synthèse, ses schémas, sa notation, de sa note A4 le bandeau, la conclusion, les hypothèses et le
plan de principe, et les libellés de ses pinces (``PINCES`` : « e1,min », le nom que ses formules lisent)."""
from acier.assemblages import note_a3 as A3
from acier.assemblages import note_a3_mots as MOTS
from acier.assemblages.note_kit import MSB
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import peindre
from . import developpement, schemas, synthese
from .note import Note, PlanPrincipePA, TITRE, segments_hypotheses
from .notation import ref_courte, LEGENDE_REFERENCES, NOTATIONS

PINCES = {"e1p": "Platine – e1,min = min(e1 ; e1')", "e2p": "Platine – e2 (bord latéral)", "p1": "Entraxe p1",
          "p3": "Entraxe des files p3 (p2 du Tab. 3.3)"}

TYPE = A3.Type(cle="platine_about", titre=TITRE, note=Note, plan=PlanPrincipePA, developpement=developpement,
               synthese=synthese, schemas=schemas, ref=ref_courte, hypotheses=MOTS.hypotheses(segments_hypotheses, MSB),
               legende=LEGENDE_REFERENCES, notations=NOTATIONS, peindre=peindre, pinces=PINCES)


def generer_note(R, infos=None, chemin=None):
    """La note A3 (bytes) : pages de calcul, puis le plan de principe. ``dernier_rendu`` garde ce qui a été imprimé."""
    global dernier_rendu, derniers_avertissements
    octets, dernier_rendu = A3.generer(TYPE, R, infos, chemin)
    derniers_avertissements = dernier_rendu.avertissements
    return octets


dernier_rendu = None
derniers_avertissements = []
