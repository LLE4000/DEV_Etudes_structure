# -*- coding: utf-8 -*-
"""La note A3 paysage du JOINT PAR ÉCLISSES — le générateur de sa note au gabarit A3 des notes acier, à la signature
``generer_note(R, infos, chemin)`` : le document l'appelle (``acier/assemblages/note_a3.py`` :
``generateur``, lot NA3).

Ce fichier ne fait que NOMMER ce que la note A3 lit de ce type : son développement (``developpement.py``, les lignes
que le moteur écrit), sa synthèse, ses schémas (élévation et vue en plan d'une semelle dans la colonne du dessin ; la
coupe reste au plan de principe), sa notation, de son ``note.py`` le bandeau, la conclusion (avec la résistance du joint
en flexion), les hypothèses et le plan de principe — la part de l'âme dans les efforts (02/01/2027), et ses COMBINAISONS,
un chapitre de données quand il y en a plusieurs : les efforts de chacune à l'axe du joint, celui des couvre-joints de chaque
semelle et son taux (que la note sans les taux tait), tels que le moteur les pose (``R.cas``), après les pinces. Chaque
vérification nomme la combinaison qui la gouverne."""
from acier.formats import F
from acier.assemblages import note_a3 as A3
from acier.assemblages import ed_saisi as ES
from acier.assemblages import note_a3_mots as MOTS
from acier.assemblages.schemas_peintre import peindre
from acier.note_a3.composer import ligne, signe
from acier.note_a3.page import Bloc, Tableau
from acier.note_a3.taux import DECIMALES, pct_vu
from . import developpement, schemas, synthese
from .note import Note, PlanPrincipeEC, TITRE, _Synthese, segments_hypotheses
from .notation import ref_courte, LEGENDE_REFERENCES, NOTATIONS

TITRE_PARTAGE, REF_PARTAGE = "Part de l'âme", "P398 §4.3"
TITRE_COMBINAISONS = "Combinaisons"
REF_COMBINAISONS = "efforts à l'axe du joint (kN, kNm) ; F : effort des couvre-joints d'une semelle"


def combinaisons(R, sans):
    """Le chapitre des combinaisons (``R.cas``), quand il y en a plusieurs : N, V, M, F sup., F inf. et, avec les
    taux, celui de la combinaison (la vérification la plus chargée sous elle)."""
    if len(R.cas) < 2:
        return []
    ent = ["Combinaison", "NEd", "VEd", "MEd", "F sup.", "F inf."] + ([] if sans else ["taux"])
    # (lot DH, étape 4, K5.3a) N, V, M d'une combinaison sont des SAISIES : écrites telles que saisies (« 300,125 ») ;
    # les efforts des couvre-joints, calculés, gardent leur règle
    lignes = [[c.nom] + [ES.saisie(v, nd) for v, nd in ((c.N, 1), (c.V, 1), (c.M, 2))]
              + [signe(F(v, nd)) for v, nd in ((c.F_s, 1), (c.F_i, 1))]
              + ([] if sans else [pct_vu(c.eta, c.eta <= 1 + 1e-9, DECIMALES)]) for c in R.cas]
    larg = [0.34, 0.11, 0.11, 0.11, 0.11, 0.11] + ([] if sans else [0.11])
    tab = Tableau(ent, lignes, droite=tuple(range(1, len(ent))), largeurs=[x / sum(larg) for x in larg])
    return [Bloc(cle="combinaisons", titre=TITRE_COMBINAISONS, ref=REF_COMBINAISONS, eta=None, ok=None, lignes=[tab])]


def donnees(R, sans):
    """Les données propres au joint : la part de l'âme dans les efforts (``developpement.partage``), puis les combinaisons."""
    return [Bloc(cle="partage", titre=TITRE_PARTAGE, ref=REF_PARTAGE, eta=None, ok=None, lignes=[ligne(s) for s in developpement.partage(R)]),
            *combinaisons(R, sans)]


class Synthese(_Synthese):
    """La synthèse que la note lit : celle de son ``note.py`` (les noms des pièces abrégés dans le bandeau) et l'ordre des
    éléments de l'écran (``synthese.ELEMENTS``)."""
    ELEMENTS = synthese.ELEMENTS


TYPE = A3.Type(cle="eclisses", titre=TITRE, note=Note, plan=PlanPrincipeEC, developpement=developpement,
               synthese=Synthese, schemas=schemas, ref=ref_courte, hypotheses=MOTS.hypotheses(segments_hypotheses),
               legende=LEGENDE_REFERENCES, notations=NOTATIONS, peindre=peindre, donnees=donnees)


def generer_note(R, infos=None, chemin=None):
    """La note A3 (bytes) : pages de calcul, puis le plan de principe. ``dernier_rendu`` garde ce qui a été imprimé."""
    global dernier_rendu, derniers_avertissements
    octets, dernier_rendu = A3.generer(TYPE, R, infos, chemin)
    derniers_avertissements = dernier_rendu.avertissements
    return octets


dernier_rendu = None
derniers_avertissements = []
