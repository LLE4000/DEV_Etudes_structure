# -*- coding: utf-8 -*-
"""Synthèse des vérifications du joint par éclisses, regroupées par pièce — la même structure que les autres
assemblages (écran, note, export). Rien n'est recalculé.

Les vérifications d'un groupe de semelle portent un suffixe : ``_f`` quand les deux semelles ont la même
disposition (une seule ligne, la semelle la plus chargée), ``_s`` et ``_i`` quand elles se règlent à part."""
from .notation import ref_courte
from .verifs import G_BS, G_CJ, G_SE, G_BA, G_EC, G_AM, G_ELS
from acier.assemblages.synthese_commune import lectures

SUFFIXES = (("f", ""), ("s", " – sup."), ("i", " – inf."))


def _par_semelle(lignes):
    return [(k + "_" + s, lab + de) for s, de in SUFFIXES for k, lab in lignes]


TABLES = [
    ("boulons_semelle", G_BS, _par_semelle([("bv", "Cisaillement"), ("gl", "Glissement"), ("pdf", "Pression diamétrale – semelle"),
                                            ("pde", "Pression diamétrale – couvre-joint ext."),
                                            ("pdi", "Pression diamétrale – demi-plats int.")])),
    ("couvre_joints", G_CJ, _par_semelle([("cte", "Extérieur – traction"), ("cce", "Extérieur – compression"),
                                          ("cbe", "Extérieur – rupture de bloc"), ("cti", "Intérieurs – traction"),
                                          ("cci", "Intérieurs – compression"), ("cbi", "Intérieurs – rupture de bloc")])),
    ("semelles", G_SE, _par_semelle([("stn", "Traction – section nette"), ("sbl", "Rupture de bloc")])),
    ("boulons_ame", G_BA, [("bv_w", "Cisaillement du groupe"), ("gl_w", "Glissement"), ("pd_a", "Pression diamétrale – âme"),
                           ("pd_e", "Pression diamétrale – éclisses")]),
    ("eclisses", G_EC, [("ecg", "Cisaillement brut"), ("ecn", "Cisaillement net"), ("ecb", "Rupture de bloc"),
                        ("evm", "Contraintes – section nette"), ("efn", "Flexion + N – section brute")]),
    ("ame", G_AM, [("avn", "Cisaillement net"), ("avm", "Contraintes – section nette"), ("abl", "Rupture de bloc (traction)")]),
    ("service", G_ELS, _par_semelle([("els_cj", "Couvre-joints"), ("els_se", "Semelle")])
     + [("els_ec", "Éclisses – Von Mises"), ("els_am", "Âme – Von Mises")]),
]
ELEMENTS = [(G_BS, "Boulons de semelle"), (G_CJ, "Couvre-joints"), (G_SE, "Semelles"), (G_BA, "Boulons d'âme"),
            (G_EC, "Éclisses"), (G_AM, "Âme"), (G_ELS, "Service")]


COURT, court, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte)


def combinaisons(R):
    """Les combinaisons, leurs efforts et leur taux : [(nom, N, V, M, F_s, F_i, η, vérification la plus chargée)]."""
    return [(c.nom, c.N, c.V, c.M, c.F_s, c.F_i, c.eta, COURT.get(c.cle, c.cle)) for c in R.cas]
