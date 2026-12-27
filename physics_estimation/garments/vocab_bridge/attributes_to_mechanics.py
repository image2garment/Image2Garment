"""
Map I2G-Attributes labels to the categories of I2G-Mechanics.

The fabric model predicts I2G-Attributes labels. The physics model was fitted on I2G-Mechanics, which has 33
composition features and its own fabric families and structures. The tables below connect the two.

  1. Every conversion returns a report of what was mapped, what was not, and how much of the composition is missing.
  2. A family with very few I2G-Mechanics fabrics is mapped to a related, better supported one (MIN_FAMILY_SUPPORT).
  3. Choices without an exact counterpart have a note in the table.
"""

from __future__ import annotations

# ── I2G-Mechanics target vocabularies ────────────────────────────────────────────────────────────
# Mirrors PhysicsParameterPredictor.feature_names[:33] / family_encoder / structure_encoder.
# validate_against_model() below checks these have not drifted from the fitted pickle.

MECHANICS_FIBERS = [
    'Acrylic', 'Alpaca', 'Angora', 'Cashmere', 'Cotton', 'Cupro', 'Hemp', 'Jute', 'Linen',
    'Lyocell', 'Metallic', 'Modal', 'Nylon', 'Organic_Cotton', 'PE', 'PP', 'PU', 'PVC',
    'Polyester', 'Raccoon', 'Recycled_Nylon', 'Recycled_Polyester', 'Silk', 'Spandex',
    'Supima_Cotton', 'TENCEL', 'TPE', 'TPU', 'Triacetate', 'Viscose_Rayon',
    'Viscose_from_Bamboo', 'Wool', 'vinyl_acetate_copolymer',
]

MECHANICS_STRUCTURES = ['Knit', 'Lining', 'Others', 'Woven']

# Fabrics per family.
# Used to refuse mapping onto categories with very few fabrics.
MECHANICS_FAMILY_COUNTS = {
    'Jersey': 277, 'Canvas': 242, 'Plain': 160, 'Twill': 133, 'Tricot': 40, 'Satin': 38,
    'Poplin': 33, 'Plaid': 31, 'Dobby': 30, 'Jacquard Knit': 23, 'Double Knit / Interlock': 20,
    'Plain Weave': 19, 'Mesh / Tulle': 18, 'Interlining': 17, 'Rib': 17, 'PVC': 17,
    'Dobby / Jacquard': 16, 'Lace': 15, 'Taffeta': 13, 'Double Weave': 13, 'Corduroy': 13,
    'Denim': 12, 'Vegan Leather': 12, 'Fleece': 12, 'Stretch Lining': 12,
    'Chambray / Oxford': 12, 'Voile': 11, 'Chiffon': 10, 'Seersucker': 10, 'Taffeta Lining': 9,
    'Vegan Fur': 8, 'Crepe / CDC': 6, 'Flannel': 6, 'Ripstop': 5, 'Pique': 5,
    'Jersey/Single Jersey': 5, 'Jacquard Woven': 5, 'Jacquard / Brocade': 4, 'Tweed': 4,
    'Memory': 3, 'Loop Terry': 3, 'Interlock': 3, 'Tulle': 3, 'Pointelle': 2, 'Challis': 2,
    'Waffle': 2, 'Circular Knit Spacer': 2, 'Georgette': 2, 'Organza': 2, 'French Terry': 2,
    'Gauze / Double Gauze': 2, 'Damask': 2, 'Oxford': 2, 'Duchess Satin': 2, 'Velvet': 1,
    'Sequin': 1, 'Ponte': 1, 'Clip Jacquard': 1, 'Vegan Suede': 1, 'Crepe': 1,
}

# Below this many I2G-Mechanics rows, a family maps to its structural fallback instead.
MIN_FAMILY_SUPPORT = 3

# ── Material map: I2G-Attributes fibre name -> I2G-Mechanics composition feature ─────────────────
# None = no counterpart in I2G-Mechanics's 33 features; the mass becomes residual (see RESIDUAL_POLICY).

MATERIAL_MAP = {
    # direct
    'Cotton': 'Cotton',
    'Polyester': 'Polyester',
    'Linen': 'Linen',
    'Wool': 'Wool',
    'Acrylic': 'Acrylic',
    'Lyocell': 'Lyocell',
    'Modal': 'Modal',
    'Nylon': 'Nylon',
    'Cupro': 'Cupro',
    'Alpaca': 'Alpaca',
    'Polyethylene': 'PE',
    'Polyurethane': 'PU',
    'Polyvinylchloride': 'PVC',
    'Hemp': 'Hemp',
    'Jute': 'Jute',
    'Silk': 'Silk',
    'Cashmere': 'Cashmere',

    # synonym / trade-name
    'Elastane': 'Spandex',
    'Viscose': 'Viscose_Rayon',
    'Rayon': 'Viscose_Rayon',
    'Bamboo': 'Viscose_from_Bamboo',
    'Metallic Fibres': 'Metallic',
    'Metallised Fibres': 'Metallic',
    'Acetate': 'Triacetate',          # I2G-Mechanics has no plain acetate; triacetate is the near neighbour
    'Polyacrylate': 'Acrylic',        # acrylic-family polymer
    'Polyamide Cotton Viscose Mix': None,   # a blend name, no ratio recoverable -> residual

    # judgement calls
    'Elastomultiester': 'Spandex',    # polyester-based elastic fibre; I2G-Mechanics has no separate slot
    'Elastic': 'Spandex',             # generic elastic content
    'Cellulose': 'Viscose_Rayon',     # regenerated cellulose
    'Ramie': 'Linen',                 # bast fibre, closest I2G-Mechanics analogue (Hemp also defensible)
    'Aluminium': 'Metallic',
    'Metal': 'Metallic',
    'Copper': 'Metallic',
    'Plastic': None,                  # unspecified polymer; PE/PVC/PU would each be a guess
    'Cotton Viscose Mix': None,       # blend name without ratio
    'Other Fibres': None,
    'Other Materials': None,          # same as Other Fibres: unspecified, no counterpart
    'Wood': None,
    'Glass': None,                    # glass fibre; I2G-Mechanics has no mineral feature but Metallic
    'Polyethersulfone': None,
    'Leather': None,                  # I2G-Mechanics has NO leather composition feature - see LEATHER_POLICY
}

# What to do with composition mass whose fibre has no I2G-Mechanics feature.
#   'renormalize' - scale the mapped fibres up to 100% and record the residual
#   'drop'        - leave the vector summing to <100 (stock behaviour, but reported)
RESIDUAL_POLICY = 'renormalize'

# ── Family map: I2G-Attributes family -> I2G-Mechanics family ────────────────────────────────────
# (target, fallback_if_under_supported, note)

FAMILY_MAP = {
    # woven, direct
    'plain':       ('Plain', None, ''),
    'poplin':      ('Poplin', None, ''),
    'twill':       ('Twill', None, ''),
    'denim':       ('Denim', None, ''),
    'satin':       ('Satin', None, ''),
    'taffeta':     ('Taffeta', None, ''),
    'canvas':      ('Canvas', None, ''),
    'corduroy':    ('Corduroy', None, ''),
    'chambray':    ('Chambray / Oxford', None, ''),
    'voile':       ('Voile', None, ''),
    'chiffon':     ('Chiffon', None, ''),
    'flannel':     ('Flannel', None, ''),
    'crepe':       ('Crepe / CDC', None, "I2G-Mechanics splits Crepe (1 row) from Crepe / CDC (6)"),
    'organza':     ('Organza', 'Plain', 'Organza has 2 I2G-Mechanics rows'),
    'velvet':      ('Velvet', 'Dobby', 'Velvet has 1 I2G-Mechanics row; Dobby is the pile-weave parent'),
    'gingham':     ('Plaid', None, 'check pattern; Plaid(31) over Chambray/Oxford(12)'),
    'cheesecloth': ('Gauze / Double Gauze', 'Plain', 'Gauze has 2 I2G-Mechanics rows'),
    'plisse':      ('Dobby', None, 'textured surface weave'),
    'jacquard':    ('Dobby / Jacquard', None, ''),
    'broderie':    ('Plain', None, 'embroidered plain weave; base structure is what I2G-Mechanics models'),

    # knit
    'jersey':      ('Jersey', None, ''),
    'rib_knit':    ('Rib', None, ''),
    'rib knit':    ('Rib', None, ''),
    'tricot':      ('Tricot', None, ''),
    'fleece':      ('Fleece', None, ''),
    'pique':       ('Pique', None, ''),
    'interlock':   ('Interlock', 'Double Knit / Interlock', 'Interlock has 3 I2G-Mechanics rows'),
    'french terry': ('French Terry', 'Loop Terry', 'French Terry has 2 I2G-Mechanics rows'),
    'ponte':       ('Ponte', 'Double Knit / Interlock', 'Ponte has 1 I2G-Mechanics row'),
    'scuba':       ('Double Knit / Interlock', None, 'double-knit bonded fabric'),
    'milano knit': ('Double Knit / Interlock', None, ''),
    'terry':       ('Loop Terry', None, ''),

    # specialty
    'mesh':        ('Mesh / Tulle', None, ''),
    'tulle':       ('Tulle', 'Mesh / Tulle', 'Tulle has 3 I2G-Mechanics rows'),
    'lace':        ('Lace', None, ''),
    'crochet':     ('Mesh / Tulle', None, 'open looped structure'),
    'sequin':      ('Sequin', 'Plain', 'Sequin has 1 I2G-Mechanics row; base fabric is usually plain'),
    'metallic':    ('Plain', None, 'metallic is a finish; base structure usually plain'),
    'leather':     ('Vegan Leather', None, ''),

    # further families
    'dobby':       ('Dobby', None, 'exact counterpart; Dobby is I2G-Mechanics\'s 9th best-supported family (30 rows)'),
    'seersucker':  ('Seersucker', None, 'exact counterpart'),
    'oxford':      ('Chambray / Oxford', None,
                    'I2G-Mechanics also has a bare Oxford (2 rows, under MIN_FAMILY_SUPPORT)'),
    'tweed':       ('Tweed', None, 'exact counterpart'),
    'herringbone': ('Twill', None, 'herringbone is a twill variant; I2G-Mechanics has no separate class'),
    'waffle knit': ('Waffle', 'Rib', 'Waffle has 2 I2G-Mechanics rows'),
    'cable knit':  ('Jacquard Knit', 'Jersey',
                    'judgement call: a patterned weft knit; I2G-Mechanics has no cable class'),
    'boucle':      ('Tweed', 'Plain',
                    'judgement call: I2G-Mechanics has no boucle; Tweed is its nearest novelty woven'),
    'bengaline':   ('Plain', None, 'a crosswise-ribbed plain-weave derivative'),
    'burnout':     ('Velvet', 'Dobby',
                    'devore is an etched pile; Velvet has 1 I2G-Mechanics row, Dobby is the pile-weave parent'),
    'slinky':      ('Jersey', None,
                    'slinky/ITY is a smooth weft-knit jersey; I2G-Mechanics has no slinky class, and '
                    'Jersey is its best-supported family (277 rows)'),
    'pointelle':   ('Pointelle', 'Jersey', 'Pointelle has 2 I2G-Mechanics rows'),
    'sweatshirt':  ('Fleece', None,
                    'brushed-back weft knit; can be french terry or fleece'),
    'neoprene':    (None, None,
                    'foamed rubber sheet. I2G-Mechanics has no counterpart - Vegan Leather is a hide '
                    'imitation and Double Knit is a knit, and neither carries neoprene physics. '
                    'Reported as unmapped rather than guessed.'),

    'unknown':     (None, None, 'no family signal'),
}

STRUCTURE_MAP = {
    'woven': 'Woven',
    'knit': 'Knit',
    'others': 'Others',
    # I2G-Mechanics has no leather structure. The family map carries the leather signal.
    'leather': 'Others',
    # 'unknown' has no entry: convert_structure returns None and reports it.
    # The I2G-Mechanics structure 'Lining' has no counterpart in I2G-Attributes.
}

# ── Leather policy ───────────────────────────────────────────────────────────────────────────────
# I2G-Mechanics has no leather composition feature. Its 13 leather-family rows carry unrelated shell
# fibres (Wool_100 x3, PE_100 x3, Raccoon_100 x2, Recycled_Polyester_100 x2, PU_100 x1,
# Metallic_20+PU_80 x1, Polyester_100 x1), so composition carries almost no leather signal
# there; the family category does. Policies:
#   'keep'  - map family to Vegan Leather, pass the predicted composition through (default)
#   'pu100' - also force composition to 100% PU, the only leather-specific fibre in I2G-Mechanics
LEATHER_POLICY = 'keep'

LEATHER_FAMILIES = {'leather', 'vegan leather', 'faux leather', 'suede', 'vegan suede'}


# ── Conversion ──────────────────────────────────────────────────────────────────────────────────

def convert_structure(structure):
    """I2G-Attributes structure type -> I2G-Mechanics structure class. Returns (value, note)."""
    if structure is None:
        return None, 'missing'
    key = str(structure).strip().lower()
    if key in STRUCTURE_MAP:
        return STRUCTURE_MAP[key], ''
    if str(structure).strip() in MECHANICS_STRUCTURES:
        return str(structure).strip(), ''
    return None, f"unmapped structure '{structure}'"


def convert_family(family, min_support=MIN_FAMILY_SUPPORT, support=None, known=None):
    """I2G-Attributes fabric family -> I2G-Mechanics family category. Returns (value, note).

    `known` is the loaded model's fitted category list. Different I2G-Mechanics models are fitted on
    different splits - the RF encoder has 60 categories, the TabPFN one 53, because the
    singletons (Velvet, Ponte, French Terry, ...) fall outside its train split. A target the
    loaded model has never seen would encode to the unknown value, so it falls back instead.
    """
    if family is None:
        return None, 'missing'
    support = MECHANICS_FAMILY_COUNTS if support is None else support
    known = None if known is None else {str(f) for f in known}
    key = str(family).strip().lower().replace('_', ' ')
    key = {'rib knit': 'rib_knit'}.get(key, key)

    if key not in FAMILY_MAP:
        # already an I2G-Mechanics category name?
        exact = {f.lower(): f for f in (known or support)}
        if key in exact:
            return exact[key], 'passed through as an I2G-Mechanics category'
        return None, f"unmapped family '{family}'"

    target, fallback, note = FAMILY_MAP[key]
    if target is None:
        return None, note

    reasons = []
    if support.get(target, 0) < min_support:
        reasons.append(f'{target} has {support.get(target, 0)} I2G-Mechanics rows (<{min_support})')
    if known is not None and target not in known:
        reasons.append(f'{target} is not a fitted category of this model')

    if reasons and fallback and (known is None or fallback in known):
        return fallback, f"{'; '.join(reasons)} -> {fallback}. {note}".strip()
    if known is not None and target not in known:
        return None, f"{'; '.join(reasons)}; no usable fallback"
    return target, note


def convert_composition(materials, residual_policy=RESIDUAL_POLICY):
    """I2G-Attributes {fibre: pct} -> I2G-Mechanics {feature: pct}.

    Returns (converted, report). report holds the unmapped fibres and the residual percent,
    so a caller can tell a genuine 100% polyester from a vector that lost half its mass.
    """
    converted, unmapped, residual = {}, {}, 0.0

    for fibre, pct in (materials or {}).items():
        pct = float(pct)
        name = str(fibre).strip()
        target = MATERIAL_MAP.get(name, MATERIAL_MAP.get(name.title(), '__missing__'))
        if target == '__missing__':
            unmapped[name] = pct
            residual += pct
            continue
        if target is None:
            unmapped[name] = pct
            residual += pct
            continue
        converted[target] = converted.get(target, 0.0) + pct

    mapped_total = sum(converted.values())
    renormalized = False
    if residual_policy == 'renormalize' and mapped_total > 0 and residual > 0:
        scale = 100.0 / mapped_total
        converted = {k: v * scale for k, v in converted.items()}
        renormalized = True

    report = {
        'unmapped': unmapped,
        'residual_pct': residual,
        'mapped_pct': mapped_total,
        'renormalized': renormalized,
        'unknown_names': [n for n in unmapped if n not in MATERIAL_MAP],
    }
    return converted, report


def to_vector(converted):
    """I2G-Mechanics {feature: pct} -> the 33-length vector the RF expects."""
    idx = {name: i for i, name in enumerate(MECHANICS_FIBERS)}
    vec = [0.0] * len(MECHANICS_FIBERS)
    for name, pct in converted.items():
        vec[idx[name]] += float(pct)
    return vec


def composition_string(converted):
    """I2G-Mechanics {feature: pct} -> 'Polyester_95+Spandex_5', highest first (for logging)."""
    items = sorted(converted.items(), key=lambda kv: kv[1], reverse=True)
    return '+'.join(f'{k}_{int(round(v))}' for k, v in items if v > 0) or 'Unknown'


def convert_row(structure, family, materials, leather_policy=LEATHER_POLICY,
                residual_policy=RESIDUAL_POLICY, min_support=MIN_FAMILY_SUPPORT, known=None):
    """Full stage-1 -> stage-2 conversion for one garment.

    Returns (metadata, report). metadata is None when a required field could not be mapped;
    report always explains why.
    """
    mechanics_structure, structure_note = convert_structure(structure)
    mechanics_family, family_note = convert_family(family, min_support=min_support, known=known)

    is_leather = str(family).strip().lower() in LEATHER_FAMILIES if family else False
    if is_leather and leather_policy == 'pu100':
        converted, composition_report = {'PU': 100.0}, {
            'unmapped': {}, 'residual_pct': 0.0, 'mapped_pct': 100.0,
            'renormalized': False, 'unknown_names': [],
            'note': 'composition forced to PU_100 by leather policy',
        }
    else:
        converted, composition_report = convert_composition(materials, residual_policy=residual_policy)

    report = {
        'structure_note': structure_note,
        'family_note': family_note,
        'composition': composition_report,
        'material_composition': composition_string(converted),
        'leather': is_leather,
    }

    if mechanics_structure is None or mechanics_family is None or not converted:
        report['dropped'] = (
            'structure unmapped' if mechanics_structure is None else
            'family unmapped' if mechanics_family is None else 'no mappable composition'
        )
        return None, report

    metadata = {
        'structure': mechanics_structure,
        'family': mechanics_family,
        'compositions': to_vector(converted),
        'material_composition': report['material_composition'],
        'weight': 0.0,
        'thickness': 0.0,
    }
    return metadata, report


def validate_against_model(model):
    """Check the tables still match the fitted pickle. Returns a list of problems."""
    problems = []
    fitted_compositions = list(model.feature_names[:len(MECHANICS_FIBERS)])
    if fitted_compositions != MECHANICS_FIBERS:
        problems.append(f'composition features drifted: {set(fitted_compositions) ^ set(MECHANICS_FIBERS)}')

    fitted_structures = [str(s) for s in model.structure_encoder.classes_]
    for value in set(STRUCTURE_MAP.values()):
        if value not in fitted_structures:
            problems.append(f"structure '{value}' not in fitted encoder {fitted_structures}")

    # Check the EFFECTIVE conversion, not every listed target: a target that this model was
    # not fitted on is fine as long as convert_family() routes it to a fallback the model has.
    fitted_families = {str(f) for f in model.family_encoder.categories_[0]}
    for key in FAMILY_MAP:
        resolved, note = convert_family(key, known=fitted_families)
        if resolved is None and FAMILY_MAP[key][0] is not None:
            problems.append(f"family '{key}' resolves to nothing for this model ({note})")
        elif resolved is not None and resolved not in fitted_families:
            problems.append(f"family '{key}' resolves to '{resolved}', not a fitted category")
    return problems
