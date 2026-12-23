# -*- coding: utf-8 -*-
"""LA règle « une case se lit sous le titre de SA colonne » (lot DH, étape 4, Traitement, 23/12/2026).

Au téléphone, la charte cache la colonne « formule » d'un tableau de calcul : « .vtab th.fo, .vtab td.fo { display: none } »
(site/web/css/charte.css). Un tableau dont les CASES portent « fo » et pas l'en-tête (ou l'inverse) perd ses cases et
garde leur titre : chaque valeur se lit alors sous le titre de sa voisine. Trouvé sur la capture du téléphone de la
Rigidité du sol : « 15,71 » (des MN/m³) sous « k [kN/m³] », et, dans la table des essais de plaque, k pour B sous
« k plaque » et q sous « k pour B ».

La règle, lue sur le HTML d'une réponse : dans chaque tableau « vtab » qui a un en-tête,
- chaque ligne a autant de colonnes que l'en-tête (« colspan » compté) ;
- une colonne est cachée au téléphone pour TOUTES ses cellules, titre compris, ou pour aucune.
Lue par tests/test_relations_ecrites.py (chaque pas des cas de référence des 20 modules) et tests/test_api_web_sol.py ; le
harnais mesure la même chose à l'œil, dans la fenêtre de calcul ouverte (site/web/verifier_site.js)."""
import html
import re
from html.parser import HTMLParser


class _Lecteur(HTMLParser):
    """Les tableaux d'un HTML : [{"classes", "tete": [[(fo, texte)…]…], "corps": [[…]…]}] ; un tableau imbriqué est lu à part."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._pile, self._cellule = [], [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self._pile.append({"classes": (a.get("class") or "").split(), "tete": [], "corps": [], "ou": "corps", "attente": {}})
        elif self._pile and tag == "thead":
            self._pile[-1]["ou"] = "tete"
        elif self._pile and tag in ("tbody", "tfoot"):
            self._pile[-1]["ou"] = "corps"
        elif self._pile and tag == "tr":
            self._pile[-1][self._pile[-1]["ou"]].append([])
        elif self._pile and tag in ("th", "td"):
            t = self._pile[-1]
            if not t[t["ou"]]:
                t[t["ou"]].append([])
            self._cellule = {"fo": "fo" in (a.get("class") or "").split(), "texte": "", "n": int(a.get("colspan") or 1),
                             "sur": int(a.get("rowspan") or 1)}
            t[t["ou"]][-1].append(self._cellule)

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self._cellule = None
        elif tag == "table" and self._pile:
            self.tables.append(self._pile.pop())

    def handle_data(self, data):
        if self._cellule is not None:
            self._cellule["texte"] += data


def _colonnes(lignes):
    """Les lignes d'un tableau en colonnes : chaque cellule répétée sur ses « colspan » et « rowspan »."""
    out, reste = [], {}
    for li in lignes:
        cols, file = [], list(li)
        while file or len(cols) in reste:
            k = len(cols)
            if k in reste:
                n, c = reste[k]
                cols.append(c)
                if n > 1:
                    reste[k] = (n - 1, c)
                else:
                    del reste[k]
                continue
            c = file.pop(0)
            for _ in range(c["n"]):
                if c["sur"] > 1:
                    reste[len(cols)] = (c["sur"] - 1, c)
                cols.append(c)
        out.append(cols)
    return out


_BALISE_TABLE = re.compile(r"<table\b[^>]*>|</table\s*>", re.I)


def _extraits(h: str):
    """Les tableaux du HTML, un texte par tableau de premier rang (ses tableaux imbriqués avec lui) : une réponse porte de
    gros dessins, seuls les tableaux sont lus."""
    out, prof, debut = [], 0, 0
    for m in _BALISE_TABLE.finditer(h):
        if m.group(0)[1] != "/":
            if prof == 0:
                debut = m.start()
            prof += 1
        elif prof:
            prof -= 1
            if prof == 0:
                out.append(h[debut:m.end()])
    return out


def tableaux(h: str):
    """Les tableaux « vtab » d'un HTML qui ont un en-tête : [(titres [(caché, texte)], lignes [[(caché, texte)]])]."""
    if "vtab" not in (h or ""):
        return []
    lec = _Lecteur()
    for t in _extraits(h):
        if "vtab" in t:
            lec.feed(t)
    lec.close()
    out = []
    for t in lec.tables:
        if "vtab" not in t["classes"] or not t["tete"]:
            continue
        lu = lambda cols: [(c["fo"], re.sub(r"\s+", " ", html.unescape(c["texte"])).strip()) for c in cols]  # noqa: E731
        out.append((lu(_colonnes(t["tete"])[-1]), [lu(x) for x in _colonnes(t["corps"])]))
    return out


def decalees(h: str):
    """Les lignes dont une case ne se lit pas sous le titre de sa colonne au téléphone : [texte qui le dit]."""
    out = []
    for tete, corps in tableaux(h):
        titres = [x for _f, x in tete]
        for li in corps:
            if len(li) != len(tete):
                out.append(f"{len(li)} cases sous {len(tete)} titres {titres} : {[x for _f, x in li]}")
                continue
            k = next((i for i, (a, b) in enumerate(zip(tete, li)) if a[0] != b[0]), None)
            if k is not None:
                vus_t = [x for f, x in tete if not f]
                vus_c = [x for f, x in li if not f]
                out.append(f"au téléphone, titres vus {vus_t}, cases vues {vus_c} (colonne « {titres[k]} »)")
    return out


# chaque cas : (HTML, nombre de lignes décalées)
_T = '<table class="vtab"><thead><tr>{}</tr></thead><tbody><tr>{}</tr></tbody></table>'
CAS = (
    (_T.format('<th>a</th><th class="fo">b</th><th class="n">c</th>', '<td class="nm">1</td><td class="fo">2</td><td class="n v">3</td>'), 0),
    (_T.format('<th>a</th><th>b</th><th class="n">c</th>', '<td class="nm">1</td><td class="fo">2</td><td class="n v">3</td>'), 1),
    (_T.format('<th>a</th><th class="fo">b</th><th class="n">c</th>', '<td class="nm">1</td><td>2</td><td class="n v">3</td>'), 1),
    (_T.format('<th>a</th><th>b</th>', '<td colspan="2">un message</td>'), 0),
    (_T.format('<th>a</th><th>b</th>', '<td>1</td>'), 1),
    (_T.format('<th>a</th><th>b</th>', '<td rowspan="2">1</td><td>2</td></tr><tr><td>3</td>'), 0),
    (_T.format('<th>a</th><th>b</th>', '<td class="fo">1</td><td>2</td>').replace("vtab", "bib-tab"), 0),
)
