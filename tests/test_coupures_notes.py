# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE des COUPURES DE LIGNE des notes (lot DH, correction G1 du 16/12/2026 ; classe 3 de la demande du
15/12/2026 : « corrige les trucs de manière juste »).

Sur TOUT le corpus des notes (``tests/outils_notes/corpus.py`` : les cas des suites du dépôt rejoués proprement — les
notes A3 avec et sans les taux, les notes béton, bois, garde-corps, plancher, fondations de grue, SAF, Prix des grues,
la Bibliothèque, les notes poutre et dalle, faites par le kit : ``api_web/note_poutre.py``, ``note_dalle.py``), chaque
COUPURE VUE — deux lignes d'un même repli (``Doc.wrap``, ``riche.envelopper``, les substitutions de
``riche.formule_calee``, les replis écrits à part ; un ``Paragraph`` de reportlab serait vu aussi, mais aucune note du
site n'en pose : ceux de l'ancienne mise en page sont retirés depuis le 29/12/2026) posées l'une sous l'autre — et chaque
texte TRONQUÉ par « … » sont jugés par ``tests/outils_notes/juge_coupures.py`` (par la FORME, indépendant de LA règle qui
coupe, ``ndc_pdf/coupures.py`` : lot DH, étape 3, P5 ; sa table de paires : ``tests/test_coupures.py``).

Le REGISTRE (``tests/donnees/registres/coupures_notes.json``) garde les fautes du 38a8e33, chacune marquée de sa
correction (K3.1 ; K3.3 pour la convention de ×, + et − de chaque repli, décision Q1). La garde ROUGIT sur une faute
absente du registre ET sur une entrée qui ne se reproduit plus : le registre ne peut que rétrécir.

Mesuré le 16/12/2026 (registre vidé, la garde rougit sur 38a8e33) : 5 349 coupures fautives dans 1 619 documents
(K3.1 : 3 054 ; K3.3 : 2 295). Mutations jouées dans une copie, sur des notes propres : ``Doc.wrap`` qui coupe à 80 %
de la largeur → ROUGE (239 coupures fautives, « 174,3 ⏎ N/mm² ») ; ``Doc.wrap`` sans l'insécable → vert sur 80 notes
(aucune insécable n'y tombait en fin de ligne).

La garde ne voit une coupure ou une troncature que par le RELEVÉ ; elle ne doit pas devenir AVEUGLE (lot DH, étape 3 :
une fois LA règle posée, son registre se vide — un crochet perdu la laisserait verte). D'où :
- un TÉMOIN par point d'écriture, sans corpus : ``Doc.wrap``, ``riche.envelopper``, ``riche.formule_calee`` relèvent le
  repli de leur sorte, ``Doc.fit`` et ``riche.ajuster`` leur troncature, sur un texte d'essai trop large ;
- sur le corpus ENTIER, un PLANCHER des coupures vues par sorte (``PLANCHERS`` : mesurées sur le corpus du 3ee62443 —
  rouge sous la moitié). Mutation jouée dans une copie : le crochet retiré de ``Doc.wrap`` → ROUGE.

    /usr/bin/python3.12 tests/test_coupures_notes.py        (suite lente : le corpus, généré une fois par état du code)
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import gardes as G  # noqa: E402

NOM = "coupures_notes"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1500]}]" if info and not cond else ""))


# la règle elle-même (ses cas : « Fz= », « l'EN », la convention de chaque repli)
from outils_notes import corpus as CO  # noqa: E402
from outils_notes import juge_coupures as JC  # noqa: E402

for s_, a_, b_, att_ in JC.CAS:
    vu_ = JC.juger(s_, a_, b_)
    chk(f"la règle ({s_}) : « {a_} ⏎ {b_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)

# le BANDEAU du plat d'âme (``_deux_lignes``, un repli écrit à part) : aucune source du corpus ne le produit — son repli
# est relevé et jugé ici, sur l'avis long de l'étude SCI (constat de relecture du 16/12/2026 : trois replis maison
# n'appelaient pas le relevé ; la légende de la grue et l'en-tête des tableaux A3, eux, sont dans le corpus : leurs
# mutations rougissent la garde)
# (29/12/2026, étape 5 — la suite SUIT : la mise en page A4 est retirée, et avec elle ``generer_note`` qui traçait ce
#  bandeau. Le bandeau lui-même reste — la note A3 le réemploie — mais elle range les alertes à sa conclusion : à sa
#  largeur, et sans alertes, ce repli n'a plus lieu sur le site. Tant que ``_deux_lignes`` existe, son relevé et sa
#  coupure restent gardés : le bandeau est tracé ici à la largeur d'une page A4 paysage, celle où l'avis se replie)
import io  # noqa: E402
sys.path.insert(1, RACINE)                                  # (le paquet du produit, pour le bandeau)
from acier.assemblages.poutre_poutre.plat_ame import moteur as _MPA  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import note as _NPA  # noqa: E402
from ndc_pdf import kit as _K  # noqa: E402
from ndc_pdf import releve_textes as _RT  # noqa: E402
from reportlab.lib.pagesizes import A4 as _A4, landscape as _paysage  # noqa: E402

with _RT.allume() as _r:
    _db = _K.Doc(io.BytesIO(), _paysage(_A4))
    _db.new_page(_paysage(_A4))
    _NPA.Note(_MPA.compute(dict(nuance_S="S460 N/NL", tp_u=12.5)), {"bureau": "", "date": "", "indice": "0"}, "toutes").bandeau(_db)
_b = [x for x in _r.replis if x["sorte"] == "bandeau"]
chk(f"le bandeau du plat d'âme, tracé à la largeur A4, est relevé ({len(_b)} repli(s)) et sa coupure est juste "
    f"(convention « {JC.CONVENTION['bandeau']} »)",
    bool(_b) and all(len(x["lignes"]) == 2 and not JC.juger("bandeau", *x["lignes"]) for x in _b),
    [x["lignes"] for x in _b][:2])

# les TÉMOINS des points d'écriture (lot DH, étape 3 ; constat C4 de la vérification du plan, 17/12/2026) : la garde ne
# voit une coupure ou une troncature que par le RELEVÉ ; un point d'écriture qui perdrait son crochet (``RT.ACTIF.repli``
# retiré de ``Doc.wrap``…) la rendrait AVEUGLE — et verte. Indépendants du corpus : relevé allumé, chaque point
# d'écriture reçoit un texte d'essai trop large pour sa largeur et doit relever un repli (ou une troncature) de SA sorte
from collections import Counter  # noqa: E402
from ndc_pdf import mathx as _MX  # noqa: E402
from ndc_pdf import riche as _RI  # noqa: E402
from outils_notes.replis import coupures_vues  # noqa: E402

_ESSAI = "la contrainte de la soudure vaut 174,3 N/mm² pour le cordon d'angle de la console, côté porteur"
with _RT.allume() as _t:
    _dk = _K.Doc(io.BytesIO(), _A4)
    _dk.new_page()
    _ms = _MX.MathStyle(ink=_K.hx("#000000"))
    _dk.wrap(_ESSAI, "Carlito", 8, 110)
    _RI.envelopper(_ESSAI, "Carlito", 8, _ms, 110)
    _RI.formule_calee(_dk, _K.Frame(40, 700, 70, 40), ["F_{w,Ed}", "V_{Ed}/(2·L_{w})", "125,0/(2·190)"], "0,33 kN/mm",
                      _ms, 8, cale="suite")
    _dk.fit(_ESSAI, "Carlito", 8, 110)
    _RI.ajuster(_ESSAI, "Carlito", 8, _ms, 110)
_replis = {}
for _x in _t.replis:
    _replis.setdefault(_x["sorte"], []).append(len(_x["lignes"]))
_tronques = [_x["sorte"] for _x in _t.tronques]
for _sorte, _qui in (("wrap", "Doc.wrap"), ("riche", "riche.envelopper"), ("formule", "riche.formule_calee")):
    chk(f"témoin : {_qui} relève son repli (sorte « {_sorte} ») d'un texte d'essai trop large pour sa ligne",
        any(n >= 2 for n in _replis.get(_sorte, ())), _replis)
for _sorte, _qui in (("fit", "Doc.fit"), ("riche", "riche.ajuster")):
    chk(f"témoin : {_qui} relève sa troncature (sorte « {_sorte} »)", _sorte in _tronques, _tronques)

# (constat de relecture du 18/12/2026) les deux replis faits À PART : l'en-tête d'un tableau de calcul A3 (la formule
# repliée, ``acier/note_a3/tableau_calcul.dessiner``) et la légende des diagrammes des fondations de grue
# (``beton/fondation_grue/schemas.diagrammes``) — aucune note du corpus ne les replie aujourd'hui : sans témoin, leur
# crochet perdu ne changerait aucun verdict. Chacun reçoit un texte trop large et doit relever un repli de SA sorte.
import copy as _copy  # noqa: E402
import types as _types  # noqa: E402
from acier.note_a3 import tableau_calcul as _TC  # noqa: E402
from acier.note_a3.page import Colonne as _Col, Rangee as _Rg, TableauCalcul as _Tab  # noqa: E402
from beton.fondation_grue import moteur as _MOG, schemas as _SCG  # noqa: E402
from ndc_pdf.styles import Encre as _Encre  # noqa: E402
from outils_gardes import rejeu as _RJ  # noqa: E402


def _temoin_tableau():
    """Les replis relevés d'un tableau de calcul A3 dont la formule d'en-tête ne tient pas dans sa colonne."""
    dt = _K.Doc(io.BytesIO(), _A4)
    dt.new_page()
    note = _types.SimpleNamespace(S=_Encre(), warnings=[], tableaux_imprimes=[], _cle="témoin")
    tab = _Tab(colonnes=[_Col("M", "R·(bras + Δx) + q·L²/8 − F·e + N·(h/2 − c)", "kN·m")], rangees=[_Rg("1", ["12,3"], ok=True)])
    with _RT.allume() as r:
        _TC.dessiner(note, dt, _K.Frame(40, 700, 90, 40), tab)
    return [x for x in r.replis if x["sorte"] == "tableau"]


def _temoin_legende():
    """Les replis relevés de la légende des diagrammes d'une fondation de grue (la note neuve des cas de référence) dont
    une entrée est trop longue pour sa ligne."""
    cas = next(c for c in _RJ.cas_reference().CAS["fondation_grue"] if c["nom"].startswith("note neuve"))
    etat, _rep, _ = _RJ.rejouer("fondation_grue", cas["pas"])
    res = _copy.deepcopy(_MOG.verifier(etat["fondations"][etat.get("actif", 0)]))
    el = next(e for e in res["elements"] if e.get("positions"))
    el["positions"][0]["texte"] += (" — un texte d'essai assez long pour ne jamais tenir sur une seule ligne de la légende "
                                    "des diagrammes de l'élément")
    with _RT.allume() as r:
        _SCG.diagrammes(res, el["cle"])
    return [x for x in r.replis if x["sorte"] == "legende"]


_tt, _tl = _temoin_tableau(), _temoin_legende()
chk(f"témoin : l'en-tête d'un tableau de calcul A3 relève sa formule repliée (sorte « tableau » : "
    f"{[x['lignes'] for x in _tt][:1]})", any(len(x["lignes"]) >= 2 for x in _tt), _tt)
chk(f"témoin : la légende des diagrammes des fondations de grue relève son repli (sorte « legende », {len(_tl)} repli(s))",
    any(len(x["lignes"]) >= 2 for x in _tl), _tl)
# mutations : le crochet de chacun retiré — son témoin rougit


class _SansCrochet:
    """Le relevé d'un repli retiré : ``repli`` ne relève rien (le crochet perdu)."""

    def __init__(self, sorte):
        self.sorte = sorte

    def __enter__(self):
        self.vrai = _RT.Releve.repli
        sorte = self.sorte
        vrai = self.vrai

        def repli(rel, s, *a, **k):
            return None if s == sorte else vrai(rel, s, *a, **k)
        _RT.Releve.repli = repli
        return self

    def __exit__(self, *a):
        _RT.Releve.repli = self.vrai


with _SansCrochet("tableau"):
    _mt = _temoin_tableau()
with _SansCrochet("legende"):
    _ml = _temoin_legende()
chk(f"mutations : le crochet de l'en-tête des tableaux A3 retiré ({len(_mt)} repli relevé), celui de la légende des "
    f"diagrammes de grue ({len(_ml)}) — chaque témoin rougit", not _mt and not _ml, (_mt, _ml))

actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
# le lien de chaque ligne posée à SON repli (constat du 16/12/2026 : il passait par l'adresse d'objets temporaires,
# 10 225 lignes riches pointaient vers le repli d'un autre texte) ; les coupures VUES, par sorte (le plancher, plus bas)
_faux, _n, _vues = [], 0, Counter()
for _d in CO.documents(m):
    _n += sum(1 for li in _d.releve["lignes"] if li.get("repli") is not None)
    _faux += [(_d.id,) + x for x in JC.liens_faux(_d.releve)]
    _vues.update(c[0] for c in coupures_vues(_d.releve))
    _d._rel = _d._lec = None
chk(f"chaque ligne posée d'un repli est la ligne de SON repli ({_n} lignes liées)", not _faux, _faux[:10])
# le PLANCHER des coupures vues, par sorte — sur le corpus ENTIER seulement (un corpus partiel en voit moins) : mesuré sur
# le corpus du 3ee62443 (le 01/01/2027 : les notes du garde-corps et du plancher, en A3, ne posent plus de ligne riche — 17 303
# avant) ; une garde qui en voit moins de la MOITIÉ a perdu un crochet en route
PLANCHERS = {"wrap": 37_171, "riche": 2_851, "formule": 1_575}
if m.get("partiel"):
    print(f"     (corpus partiel : le plancher des coupures vues par sorte ne se juge que sur le corpus entier — vues ici : "
          f"{dict(_vues)})")
else:
    for _sorte, _p in PLANCHERS.items():
        chk(f"plancher : {_vues[_sorte]} coupures vues de sorte « {_sorte} » (au moins la moitié des {_p} du 3ee62443)",
            _vues[_sorte] >= _p / 2, dict(_vues))
chk(f"aucune coupure fautive hors du registre ({len(actuelles)} fautes, {len(registre)} entrées au registre)",
    not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
