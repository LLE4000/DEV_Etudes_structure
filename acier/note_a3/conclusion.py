# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la CONCLUSION (une responsabilité : le verdict et les réserves ouvertes, dessinés
de la même façon dans toutes les notes).

Décision du propriétaire du 12/12/2026 : « la conclusion = le verdict et les réserves ouvertes, rien d'autre ». Le
client nomme :

- ``verdict`` : une phrase — l'état (« ASSEMBLAGE VÉRIFIÉ ») et la norme qui le fonde ; une justification que le
  verdict exige (l'articulation d'une attache, arbitrage A1) s'y ajoute, aucune hypothèse (γ, ANB : les limites et
  les hypothèses les donnent) ;
- ``etat`` : « ok », « att » (à vérifier) ou « ko » — la couleur du cadre ;
- ``reserves`` : TOUTES les réserves ouvertes, une par ligne — chaque alerte du moteur que la note ne lève pas,
  chaque point « à vérifier » —, avec ``bloquante`` (rouge) ou non (ocre). Aucune n'est résumée en « + n autre(s)
  point(s) » (relecture NA3 du 13/12/2026 : des points que le PDF ne nommait nulle part).

``dessin(conclusion)`` rend le contrat de ``page.Page.conclusion`` : ``(d, x, w) → hauteur``, dessinée au bas de la
page (``feuille.BAS``), que la mise en page pose sous le récapitulatif."""
from dataclasses import dataclass, field
from typing import List, Tuple

from ndc_pdf.kit import mix
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from acier.note_a3.feuille import BAS

S_TEXTE, LEAD = 7.2, 1.28        # le corps de la conclusion (celui de la note A4, validé le 10/12/2026)
TITRE_RESERVES = "Réserves :"
BOLD = CHARTE.GRAS


@dataclass
class Conclusion:
    verdict: str
    etat: str = "ok"                                       # « ok », « att », « ko »
    reserves: List[Tuple[str, bool]] = field(default_factory=list)   # (texte, bloquante)


def _couleur(S, etat):
    return {"ok": S.ok, "att": S.att}.get(etat, S.ko)


def dessin(conc, style=None):
    """La conclusion ``conc`` au contrat de la page : ``(d, x, w) → hauteur``, dessinée au bas de la page."""
    S = style or Encre()

    def dessiner(d, x, w):
        col = _couleur(S, conc.etat)
        larg = w - 15
        lignes = [(ln, BOLD, None) for ln in d.wrap(conc.verdict, BOLD, S_TEXTE, larg)]
        if conc.reserves:
            lignes.append((TITRE_RESERVES, S.f_b, None))
            for txt, bloquante in conc.reserves:
                for j, ln in enumerate(d.wrap(txt, S.f_b, S_TEXTE, larg - 8)):
                    lignes.append((ln, S.f_b, (S.ko if bloquante else S.att) if j == 0 else ""))
        h = len(lignes) * S_TEXTE * LEAD + 7
        y0 = BAS
        d.box(x, y0, w, h, fill=mix(col, "#FFFFFF", 0.90))
        d.box(x, y0 + 1.5, 2.0, h - 3, fill=col)
        for i, (ln, police, puce) in enumerate(lignes):
            y = y0 + h - S_TEXTE * (1.02 + i * LEAD)
            if puce is None:
                d.t(x + 9, y, ln, police, S_TEXTE, S.ink)
                continue
            if puce:
                d.box(x + 10, y - 0.4, 4.0, 4.0, fill=puce)
            d.t(x + 17, y, ln, police, S_TEXTE, S.ink)
        return h
    return dessiner
