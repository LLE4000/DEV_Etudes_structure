# -*- coding: utf-8 -*-
"""Les EXEMPLES de la platine à la main (pied de poteau) que l'écran propose de charger (rubrique « Options ») : pour
chacun, son identifiant, son titre et ses saisies. Leur VALIDATION — les valeurs imprimées par les guides, les calculs
à la main, le rejeu — est dans ``tests/bancs_assemblages/platine_manuelle.py`` : le site ne l'embarque pas.

(29/12/2026, migration vers le seul site, étape 6.) Ces lignes viennent de ``benchmark.py``, qui portait les deux.
"""
from ..entrees import CRIT_EC3

# Les quatre cas sont des calculs à la main PLASTIQUES (tronçon en T Mpl, section au nu Mpl) : leur critère
# est écrit dans leurs données. Le défaut de l'écran est devenu élastique le 31/10/2026 (charte §12) ; la
# fiche VAL-M dépendait de ce défaut sans le dire — le harnais l'a trouvé (VAL-M1, VAL-M2 « À CONTRÔLER »).
_EC3 = dict(crit=CRIT_EC3)


# l'identifiant, le titre et les saisies de chaque exemple
EXEMPLES = [
    dict(id="VAL-M1", titre="Suspente N = −100 kN, quatre boulons d'angle (±200 ; ±200), HEA 300, platine 500×500×25 S355",
         inp=dict(_EC3, N_Ed=-100, Mx_Ed=0, My_Ed=0, Vy_Ed=0)),
    dict(id="VAL-M2", titre="Suspente N = −100 kN, boulons devant les ailes (±100 ; ±215)",
         inp=dict(_EC3, tiges=[dict(x=-100, y=-215), dict(x=100, y=-215), dict(x=-100, y=215), dict(x=100, y=215)],
                  N_Ed=-100, Mx_Ed=0, My_Ed=0, Vy_Ed=0)),
    dict(id="VAL-M3", titre="Compression centrée N = 2 000 kN, HEA 300, bande c",
         inp=dict(_EC3, N_Ed=2000, Mx_Ed=0, My_Ed=0, Vy_Ed=0)),
    dict(id="VAL-M4", titre="Cisaillement Vy = 200 kN, N = 0 : pression diamétrale (Tableau 3.4)",
         inp=dict(_EC3, N_Ed=0, Mx_Ed=0, My_Ed=0, Vx_Ed=0, Vy_Ed=200)),
]
