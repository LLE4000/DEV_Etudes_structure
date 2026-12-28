# -*- coding: utf-8 -*-
"""Les LIMITES de validité de la platine d'about sur poteau — le « Périmètre de la vérification » que l'écran du site
écrit mot pour mot (``api_web/assemblages_poteau.py`` : ``non_reverifies``). Elles ont une seule source, ``..textes``
pour les huit communes à la famille et ce fichier pour la septième ; ce sont celles de l'étude, `POUTRE_POTEAU.md` §8.4
— la septième ne vaut que pour le cas (b), et sa rédaction est celle de CE module : le groupe de boulons est CENTRÉ, il
n'y a donc pas de composante ``qx = 3·MS/hp²`` du moment d'excentricité, seulement la force de chaînage.

(28/12/2026, migration vers le seul site, étape 3.) Ce fichier portait aussi le texte de l'onglet « Méthode » de l'écran
Streamlit : il est parti avec l'écran."""
from .. import textes

# Les neuf limites du §8.4 ont UNE SOURCE, ``..textes`` (consolidation du
# 02/11/2026) : les six premières et les deux dernières sont celles de la
# FAMILLE, mot pour mot. Seule la septième est rédigée ici — ``LIMITE_AME``
# ne vaut qu'en cas (b), et chaque attache la dit à sa façon : ce qui
# sollicite l'âme hors de son plan n'est pas le même (docstring de
# ``..textes``).
LIMITE_AME = ("flexion HORS PLAN de l'âme du poteau sous une traction ELU des boulons — non couverte par "
              "l'EN 1993-1-8 pour une âme non raidie (le tronçon en T suppose une aile encastrée sur une âme "
              "centrale) ; sous la force de chaînage elle est vérifiée par la formule du SCI P358 (Check 14)")


def limites(ame=True):
    """Les limites de validité pour le cas d'appui courant (``ame`` : cas b) —
    les neuf du §8.4, assemblées par la source unique de la famille."""
    return textes.limites(LIMITE_AME, ame)
