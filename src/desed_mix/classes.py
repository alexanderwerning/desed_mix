"""Class definitions used by the DESEDMix recipes."""

KNOWN_ESC50_CLASSES = (
    "dog",
    "cat",
    "vacuum_cleaner",
    "pouring_water",
    "brushing_teeth",
    "clock_alarm",
)
# Preliminary list, 2 more classes compared to known set
NOVEL_ESC50_CLASSES = (
    "cow",
    "frog",
    "hen",
    "pig",
    "rooster",
    "sheep",
    "crow",
    "insects",
)
# Reduced set of novel ESC-50 classes, as used in evaluations
NOVEL_ESC50_CLASSES_REDUCED = (
    "cow",
    "frog",
    "hen",
    "pig",
    "sheep",
    "crow",
)
DESED_MAPPED_CLASSES = {
    "dog": "Dog",
    "cat": "Cat",
    "vacuum_cleaner": "Vacuum_cleaner",
    "pouring_water": "Running_water",
    "brushing_teeth": "Electric_shaver_toothbrush",
    "clock_alarm": "Alarm_bell_ringing",
}

VARIANT_CLASSES = {
    "desed": KNOWN_ESC50_CLASSES,
    "non_desed": NOVEL_ESC50_CLASSES,
    "non_desed2": NOVEL_ESC50_CLASSES_REDUCED,
}


def classes_for_variant(variant: str):
    """Return the ESC-50 classes for a named DESEDMix variant."""
    try:
        return VARIANT_CLASSES[variant]
    except KeyError as error:
        raise ValueError(
            "Unknown variant {!r}; expected one of {}".format(
                variant, ", ".join(sorted(VARIANT_CLASSES))
            )
        ) from error
