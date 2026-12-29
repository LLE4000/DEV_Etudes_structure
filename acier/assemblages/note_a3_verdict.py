# -*- coding: utf-8 -*-
"""La note de calcul A3 des assemblages — le VERDICT (une responsabilité : le taux de l'assemblage, sa dimensionnante,
la fin du récapitulatif et la conclusion).

Relecture NA3 du 13/12/2026 :

- le TAUX d'un assemblage est celui de l'écran du site (``acier/assemblages/taux_assemblage.eta_assemblage`` : l'η
  max, porté au rapport d'une pince non conforme), écrit à une décimale (``taux_max``) — le même dans le bandeau, la
  dernière ligne du récapitulatif de la note, le récapitulatif du document du site et celui du rapport de Streamlit
  (``note_a3.ligne_recap``) ; sa DIMENSIONNANTE (``dimensionnant``) : la pince qui gouverne, la géométrie non valide,
  ou la vérification qui gouverne ;
- le récapitulatif finit par « Taux maximal … — dimensionnant : … » (le style validé le 10/12/2026, celui de la note
  du bureau) ;
- la CONCLUSION est le verdict et les réserves ouvertes, rien d'autre (décision du 12/12/2026) : la phrase du statut et
  la norme, la justification de l'articulation que l'arbitrage A1 y met, puis CHAQUE alerte du moteur et chaque point
  « à vérifier », nommés — plus de « + n autre(s) point(s) signalé(s) » que le PDF ne nommait nulle part, plus de
  « sous réserve des points signalés » qui renvoyait au bandeau, plus d'hypothèse (« γM1 : ANB belge »). Les alertes
  quittent le bandeau : elles ne sont écrites qu'une fois. Un type dont le verdict diffère (le pied de poteau) le
  compose lui-même (``Type.verdict``)."""
from acier.note_a3.conclusion import Conclusion, dessin
from acier.note_a3.document import taux_recap
from acier.note_a3.sans_taux import masquer
from acier.assemblages import taux_assemblage as TA
from acier.assemblages.note_a3_mots import vocabulaire
from acier.assemblages.note_kit import phrase_articulation

TITRE_PINCES = "Pinces et entraxes"
GEOMETRIE = "Géométrie non valide"
PINCE = "Géométrie · "                 # une pince qui gouverne : les mots de la tête de l'écran (« Géométrie · e2 »)
NORMES = "EN 1993-1-8 et EN 1993-1-1"
# ce que le bandeau du type (son ``note.py``) écrit quand il y a des alertes ; la note A3 les range dans sa conclusion
SOUS_RESERVE_TYPE = " · sous réserve des points signalés"
SOUS_RESERVE_A3 = " · réserves en conclusion"


def taux_max(R):
    """Le taux de l'assemblage, à une décimale : la règle de l'écran du site (``eta_assemblage`` est déjà borné par
    le verdict de la vérification qui gouverne : ``document.taux_recap`` ne le borne pas deux fois)."""
    return taux_recap(TA.eta_assemblage(R))


def dimensionnant(T, R):
    """Ce qui gouverne l'assemblage : la pince non conforme dont le rapport atteint l'η max (« Géométrie · S – p1 »,
    les mots de la tête de l'écran), la géométrie non valide (une alerte bloquante), ou le titre du chapitre de la
    vérification qui gouverne ; "" s'il n'y en a pas."""
    p = TA.pince_gouverne(R)
    if p is not None:
        return PINCE + vocabulaire((T.pinces or {}).get(p.id, p.lab))
    if TA.alerte_gouverne(R) is not None:
        return GEOMETRIE
    return vocabulaire(T.synthese.court(R.gov)) if R.gov else ""


def dimensionnant_bandeau(T, R, texte_type):
    """La dimensionnante du bandeau : la pince qui gouverne (« … (Tab. 3.3) »), la géométrie non valide, sinon celle
    du bandeau du type (``texte_type`` : le titre de la vérification et sa référence), au vocabulaire de la note."""
    if TA.pince_gouverne(R) is not None:
        return dimensionnant(T, R) + " (Tab. 3.3)"
    if TA.alerte_gouverne(R) is not None:
        return GEOMETRIE
    return vocabulaire(texte_type)


def bandeau_libre(T, R, texte, sans):
    """Un texte libre du bandeau du type tel que la note A3 l'écrit : le renvoi aux réserves (rangées dans la
    conclusion), sans redire la dimensionnante (« Tableau 3.3 non conforme » quand une pince gouverne, « géométrie non
    valide » quand la géométrie gouverne), le vocabulaire de la note ; sans les taux, ses seuils en fraction."""
    texte = texte.replace(SOUS_RESERVE_TYPE, SOUS_RESERVE_A3)
    if TA.pince_gouverne(R) is not None:
        texte = texte.replace(" · Tableau 3.3 non conforme", "")
    if TA.alerte_gouverne(R) is not None:
        texte = texte.replace(" · géométrie non valide", "")
    return masquer(vocabulaire(texte), sans)


def recap_fin(T, R, sans, num_pinces=None):
    """Les lignes qui ferment le récapitulatif : les pinces (leur numéro de chapitre), la géométrie quand elle ne va
    pas, puis le taux maximal (aucun sans les taux) et la dimensionnante, avec le verdict de l'assemblage — la ligne
    du style validé le 10/12/2026."""
    out = []
    if R.dist:
        out.append((TITRE_PINCES + " (EN 1993-1-8 Tab. 3.3)", bool(R.dist_ok), num_pinces or ""))
    if not R.geo_ok:
        out.append(("Géométrie de l'assemblage", False))
    gov = dimensionnant(T, R)
    if gov:
        out.append((("Dimensionnant : " if sans else "Taux maximal " + taux_max(R) + " — dimensionnant : ") + gov,
                    bool(R.verified)))
    return out


def reserves(note_type, R):
    """Les réserves OUVERTES : chaque point « à vérifier » d'une hypothèse prudente (``lignes_a_verifier``), chaque
    alerte du moteur (``alertes_bandeau`` : toutes, sauf celle qu'une ligne « à vérifier » porte déjà), la réserve de
    la poutre grugée (``R.val_N``) quand aucune alerte ne la dit — (texte, bloquante)."""
    out = [(vocabulaire(t), False) for t in note_type.lignes_a_verifier(R)]
    for a in note_type.alertes_bandeau(R):
        titre, det = note_type.alerte(a, R)
        out.append((vocabulaire(titre + (" : " + det if det else "")), bool(getattr(a, "block", False))))
    if R.get("reserve") and R.get("val_N") and not any(R.val_N in t for t, _b in out):
        out.append((vocabulaire(R.val_N), False))
    return out


def etat(R):
    """La couleur du verdict : « att » (à vérifier, raison nommée par le moteur), « ok » ou « ko »."""
    if R.verified and R.get("a_verifier"):
        return "att"
    return "ok" if R.verified else "ko"


def verdict_assemblage(R, note_type=None):
    """La phrase du verdict d'une attache poutre–poutre ou poutre–poteau : le statut et les normes ; À VÉRIFIER, la
    raison ; vérifié, la justification de l'articulation (arbitrage A1) et, pour le joint par éclisses, sa résistance
    en flexion et son classement (``suite_conclusion`` de sa ``Note``)."""
    if etat(R) == "att":
        txt = R.statut.split(" (", 1)[0] + " : " + R.a_verifier + " ; vérifié à l'ELU selon " + NORMES + " pour le reste."
    else:
        art = phrase_articulation(R) if R.verified else ""
        txt = R.statut + " à l'ELU selon " + NORMES + "." + ((" " + art[0].upper() + art[1:] + ".") if art else "")
    suite = note_type.suite_conclusion(R) if note_type is not None and hasattr(note_type, "suite_conclusion") else ""
    return txt + suite


def conclusion(T, note_type, R, sans):
    """La conclusion de la note A3 (le contrat de ``page.Page.conclusion``) : le verdict, puis les réserves ouvertes.
    ``note_type`` : la ``Note`` du type (son ``note.py``), AVANT que la note A3 ne vide son bandeau de ses alertes."""
    if T.verdict is not None:
        txt, res = T.verdict(R)
    else:
        txt, res = verdict_assemblage(R, note_type), []
    res = list(res) + reserves(note_type, R)
    return dessin(Conclusion(masquer(vocabulaire(txt), sans), etat(R), [(masquer(t, sans), b) for t, b in res]))
