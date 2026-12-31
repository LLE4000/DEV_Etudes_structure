# ndc_pdf — générateur PDF de note de calcul BA

Générateur **Python / ReportLab**, dessin vectoriel. Aucun HTML, aucun
navigateur, aucune police système : tout est embarqué.

## Ce que ça produit

Un rapport complet :

- **page de garde A4 portrait** : bandeau, cartouche PROJET / PARTIE / DATE /
  INDICE, sommaire des sections avec pastille d'état et numéro de page ;
- **une planche A4 paysage par section** : coupe cotée à gauche sur fond gris,
  dimensions / matériaux / sollicitations dessous, calculs sur deux colonnes à
  droite en flux continu.

```python
from ndc_pdf.styles import Encre
doc = Encre().build("note.pdf", SECTIONS, DOC)      # garde=False pour une planche seule
doc.save()
print(doc.warnings)                 # liste vide = rien ne déborde
```

## Modules

| Fichier | Rôle |
|---|---|
| `data.py` | **le seul fichier à brancher** sur le moteur de calcul |
| `styles.py` | mise en page, page de garde, palette |
| `mathx.py` | analyseur mini-LaTeX + rendu vectoriel des formules |
| `section.py` | dessin de la coupe béton armé |
| `kit.py` | `Doc`, `Frame`, texte, tableaux, formules, tableaux clé/valeur (un libellé jamais tronqué : au plus près de sa valeur, sinon au-dessus) ; `fit` (« … ») réservé aux champs libres d'un cartouche |
| `gabarit.py` | l'en-tête, le bandeau du taux, la page de méthode en trois colonnes et le cartouche, les mêmes pour toutes les notes A3 et A4 du site |
| `coupures.py` | LA règle « où une ligne peut finir » (lot DH, étape 3) : appelée par chaque repli du kit (`Doc.wrap`, `riche.envelopper`, l'en-tête des tableaux A3) ; la place de × + − selon la fonction de repli ; un seul repli de secours, dont le dernier cran coupe une formule d'un seul tenant à un signe de produit ou de division (décision du bureau du 18/12/2026) |
| `fonts.py` | enregistrement des polices, repli glyphes |
| `fonts/` | 25 TTF (OFL / GUST / Apache) |

## Contrat de `data.py`

```python
DOC = dict(bureau=..., date=..., indice=..., projet="", partie="", titre=...)

SECTIONS = [dict(
    poutre="Poutre 1", section="Section A",
    beton="C30/37", acier="B500", etat="Non vérifié",
    coupe=dict(b=200, h=400, enrobage=30, cadre_dia=10, d=340,
               lit_inf=dict(n=2, dia=16), lit_sup=dict(n=2, dia=16),
               b_label="b = 20 cm", h_label="h = 40 cm",
               c_label="c = 3,0 cm", d_label="d = 34 cm",
               lab_sup="Lit 1 : 2 Ø16", lab_sup2="402 mm²",
               lab_inf="Lit 1 : 2 Ø16", lab_inf2="402 mm²",
               lab_cadre="Étrier : Ø10", lab_cadre2="30 cm"),
    blocs=[("DIMENSIONS", [...]), ("MATÉRIAUX", [...]),
           ("SOLLICITATIONS", [...])],
    verifs=[dict(num=1, titre="...", items=[...], verdicts=[...])],
)]
```

Lignes de bloc : `(libellé | None, symbole | None, valeur, unité)`.

Items d'une vérification :

| Tuple | Rendu |
|---|---|
| `("f", libellé, formule)` | libellé en petit gris, formule dessous |
| `("v", libellé, symbole, valeur, unité)` | ligne libellé … symbole … valeur |
| `("t", texte)` | ligne en gras (« On prend 2 Ø16 ») |
| `("s", sous-titre)` | intertitre espacé (« ÉTRIERS ») |
| `("k", i)` | conclusion `verdicts[i]` |

Verdict : `dict(etat="ok" | "att" | "ko", texte="...")`.
Vert = vérifié, ocre = admissible à la limite, rouge = non vérifié.

## Formules

`\sqrt{...}`, `\frac{a}{b}`, `\max{a ; b ; c}`, `\min{...}`, `A_{s,req}`,
`10^{6}`, `\u{N/mm}^{2}` (unité romaine), `\res{...}` (résultat en gras
couleur), `\cdot \le \ge \tau \phi`, `(...)`.

Fractions composées en ligne avec parenthèses automatiques au dénominateur,
accolades `max{}` remplacées par un filet vertical, opérateurs en gris,
réduction de corps automatique si la formule dépasse la colonne.

## Palette

Une seule, `Encre`, au pied de `styles.py` : l'encre, l'accent, le panneau et les trois états. Changer les couleurs des
notes = changer ces quatre lignes. (Les neuf autres palettes proposées avec la maquette sont parties le 30/12/2026 : aucune
note ne les prenait.)

## Garde-fous

- `doc.warnings` liste en points ce qui sortirait de la page. Vide = bon.
- Le symbole recule automatiquement si la valeur calée à droite le toucherait.
- `NDC_FONT_DIR` pointe un autre dossier de polices si besoin.

## Étalon de référence

`reference/NOTE_DE_CALCUL.pdf` est le rendu attendu du jeu d'essai figé (`tests/outils_notes/etalon_kit.py`) ;
`tests/test_export_pdf_ndc.py` vérifie l'identité (texte strict + pixels).

Révisions de l'étalon (chaque évolution VALIDÉE du rendu le remplace) :

- **31/08/2026** — armatures en COULEUR PAR DIAMÈTRE (PALETTE_DIA,
  une teinte par Ø) à la place du rendu « acier », demandé par le
  bureau. Aucun texte modifié.

- **25/08/2026 (2)** — hachure refaite (45° conventionnel, semis par
  hachage déterministe, triangles scalènes — plus d'alignement en
  colonnes) et rendu « acier » des armatures : dégradé métallique sur
  les barres, reflet cylindrique sur les étriers. Aucun texte modifié.
- **25/08/2026** — coupe béton : l'aplat gris devient la représentation
  conventionnelle (fond blanc, hachure discrète, petits triangles et
  points), demandé par le bureau. Aucun texte modifié.
- **24/08/2026** — étalon d'origine (livraison de la maquette).

## Portage vers un autre dépôt

La fonctionnalité tient volontairement dans TROIS chemins — rien d'autre
n'a été touché :

| Chemin | Rôle |
|---|---|
| `ndc_pdf/` | ce dossier, autonome : code + polices + `reference/` (étalon) |
| `api_web/note_poutre.py`, `api_web/note_dalle.py` | le branchement : les grandeurs du moteur données au kit (`planche`) |
| `tests/test_export_pdf_ndc.py` | la suite de contrôles, dont l'identité au rendu de référence |

Copier ces trois chemins dans l'autre dépôt suffit. Dépendances :
`reportlab` (l'application — fontTools vient avec) ; `pymupdf`
(les tests uniquement). Vérification après portage :

    python tests/test_export_pdf_ndc.py     # 0 échec attendu
