# -*- coding: utf-8 -*-
"""LA NOTE À FIGURES D'UN MODULE (31/12/2026) : ce que les notes faites de planches A4 paysage ont en commun.

La garde du site ; dès deux éléments, leur récapitulatif quand le module en a un ; puis une planche par élément (``ndc_pdf/figures.py``) : à gauche un
dessin et les données, à droite les calculs. Une note ne calcule RIEN (R3) : ses nombres, ses formules et ses dessins sont ceux
du moteur et de l'écran.

    NOTE = Note("Flambement", "barres", "aucune barre", "ce que dit le pied de la garde")
    NOTE.sections(etat, calculer, planche[, recapitulatif]) -> [planche]   ValueError s'il n'y a rien à imprimer
    NOTE.pdf(etat, infos, sections) -> octets                              ValueError si une planche ne tient pas
    NOTE.fichier(etat, infos, octets)                                      ce que ``<module>.telecharger`` rend"""
import re
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

from ndc_pdf import data as ndc_data
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI
from ndc_pdf.svg import peindre_svg

from . import note_commune as NCO


class Planche(FI.PlancheAFigures):
    TITRE_MINI = 7.0              # (un nom de soixante lettres, et « (suite) »)
    title_gap, filet_tab, apres_pr = FI.PlancheAFigures.TITRE_AERE, FI.PlancheAFigures.FILET_AERE, 2.5
    donnees_libres = True

    def __init__(self, legende: str = ""):
        self.LEGENDE_GARDE = legende


S = Planche()
LARGE, COLONNE, PAGE = S.largeur_colonne({"n_cols": 1}), S.largeur_colonne(), S.largeur_colonne({"n_cols": 1, "bande": False})
# le mot et la couleur d'un verdict, par niveau de l'écran (``commun.niveau``)
ETATS = {"p": "Vérifié", "f": "À la limite", "r": "Non vérifié", "x": "Non calculé"}
BANDES = {"p": "ok", "f": "att", "r": "ko", "x": "ko"}


def panneau(titre: str, *svgs, hmax: Optional[float] = None) -> Dict:
    """Les dessins du panneau de gauche, côte à côte : (svg, sa part de la largeur) ; ``hmax`` : leur hauteur au plus — moins encore
    quand les données de dessous demandent la place."""
    tailles = [FI.taille(svg, S.coupe_w * part, hmax) for svg, part in svgs]
    haut = max(h for _w, h in tailles)

    def dessin(d, x, y, _w, h_, _s):
        k = min(1.0, h_ / haut)
        for (svg, part), (w, h) in zip(svgs, tailles):
            peindre_svg(d.c, svg, x + (S.coupe_w * part - w * k) / 2, y + (haut - h) * k, w * k, h * k, marge=0.0, riche=True)
            x += S.coupe_w * part
    return {"titre_coupe": titre, "coupe_h": haut, "dessin": dessin}


def planche(titre: str, section: str, blocs: Sequence, larges: Sequence = (), verifs: Sequence = (), **reste) -> Dict:
    """Une planche : ``larges`` en tête, sur toute la largeur, puis ``verifs`` en colonnes, numérotés à la suite ; None : rien."""
    larges, verifs = [v for v in larges if v], [v for v in verifs if v]
    for n, v in enumerate(larges + verifs):
        v["num"] = n + 1
    bas = [0, 0]                                      # (ce que les données prennent sous le dessin : ``Encre._data``, deux colonnes)
    for _t, lignes in blocs:
        bas[bas.index(min(bas))] += 26 + 13 * len(lignes)
    return {"poutre": titre, "section": section, "etat": "", "blocs": blocs, "reserve": max(bas),
            "larges": larges, "verifs": verifs, **reste}


def formules(lignes: Sequence[Dict]) -> List[tuple]:
    """Des formules de l'écran ({"parts", "res"}), en substitutions de la planche : « c/t = 134/6,5 = 20,62 ≤ 33·ε = 33,00 (classe 1) ».
    ``dit`` : une valeur qui ne se calcule pas, avec d'où elle vient ; ``redit`` : un recoupement, que la note ne reprend pas ;
    ``mots`` : ses derniers membres, des mots que la note dit ailleurs (« somme sur 81 tranches »). La borne d'un membre (« ≤ 1 ») se
    lit après le résultat."""
    out = []
    for li in lignes:
        res, signe, suite = re.sub(r"(?<=\d) (?=[^\d\s≤>=·(]+$)", "\u00a0", li["res"]).partition(next((x for x in (" ≤ ", " > ", " (") if x in li["res"]), "\0"))
        limite, _, classe = suite.partition(" · ")
        membres = li["parts"][:len(li["parts"]) - li.get("mots", 0)]
        borne = " ≤ 1" * any(m.endswith(" ≤ 1") for m in membres)
        if li.get("dit"):
            out.append(("pr", f"${RI.tex(li['parts'][0])}$ = {res} — {RI.auto(' : '.join(membres[1:]).replace(' × ', ' × '))}"))
        elif not li.get("redit"):
            out.append(FI.substitution([m.removesuffix(" ≤ 1") for m in membres], res, suite=signe.lstrip() + limite + (f" ({classe})" if classe else "") + borne.lstrip()))
    return out


def case(texte: str, retenue: bool = False) -> tuple:
    """Une case d'un tableau de valeurs ; la retenue en gras, sur un fond."""
    return ("num", texte, retenue, retenue)


def retenu(titre: str, texte: str, valeur: str, *notes: str) -> Dict:
    """Le résultat d'une consultation, qui ne se vérifie pas : une bande, sa valeur à droite ; ``notes`` : ce qu'il faut en savoir."""
    return {"titre": titre, "verdicts": [{"texte": RI.auto(texte), "etat": "res", "riche": True, "cale": valeur}],
            "items": [("k", 0), *(("pr", RI.auto(x)) for x in notes)]}


def colonnes(*cols: Sequence[Optional[Dict]]) -> List[Dict]:
    """Des blocs, colonne par colonne : le dernier de chacune passe à la suivante."""
    cols = [[v for v in col if v] for col in cols]
    for col in cols[:-1]:
        col[-1]["items"].append(("saut",))
    return [v for col in cols for v in col]


def textes(titre: str, lignes: Sequence[str]) -> Optional[Dict]:
    """Un bloc de phrases (hypothèses, avertissements) ; None sans phrase."""
    return {"titre": titre, "items": [("pr", RI.auto(x)) for x in lignes]} if lignes else None


class Note:
    def __init__(self, titre: str, cle: str, rien: str, legende: str, titre_note: str = "Note de calcul — {}"):
        self.titre, self.cle, self.rien, self.style, self.titre_note = titre, cle, rien, Planche(legende), titre_note.format(titre)

    def sections(self, etat: Dict, calculer: Callable, une: Callable, recapitulatif: Optional[Callable] = None) -> List[Dict]:
        """``calculer`` (élément), puis ``une`` (élément, calcul, rang) : sa planche, ou ses planches — aucune : il n'a rien à imprimer."""
        elements = etat.get(self.cle) or []
        rs = [calculer(e) for e in elements]
        pages = [p for i, (e, r) in enumerate(zip(elements, rs)) for x in [une(e, r, i)] for p in (x if isinstance(x, list) else [x])]
        if not pages:
            raise ValueError(f"La note n'a {self.rien} : rien à imprimer.")
        return ([recapitulatif(elements, rs)] if recapitulatif and len(rs) > 1 else []) + pages

    def nom(self, etat: Dict, infos: Optional[Dict]) -> str:
        return NCO.nom_note(infos, etat.get(self.cle), self.titre)

    def pdf(self, etat: Dict, infos: Optional[Dict], sections: List[Dict]) -> bytes:
        doc = ndc_data.construire_doc(NCO.infos_doc(self.nom(etat, infos), infos, self.titre), datetime.today().strftime("%d/%m/%Y"))
        return self.style.note(sections, dict(doc, titre=self.titre_note))

    def fichier(self, etat: Dict, infos: Optional[Dict], octets: bytes) -> Dict:
        return NCO.fichier(self.nom(etat, infos), octets)
