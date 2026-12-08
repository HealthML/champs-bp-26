"""How far case metadata alone goes: the same linear probe on one-hot site, scanner, age, sex.
A reference for reading the embedding scores, not a model anyone should use."""

import pandas as pd

from bp26.specialize.probe import cohort_slides, evaluate

SETS = {
    "metadata_site": ["site", "slide_source"],
    "metadata_age_sex": ["age_group", "sex"],
    "metadata_all": ["site", "slide_source", "age_group", "sex"],
}

if __name__ == "__main__":
    slides = cohort_slides().drop_duplicates("slide_id")
    for name, columns in SETS.items():
        onehot = pd.get_dummies(slides[columns].fillna("missing")).to_numpy(float)
        evaluate(name, list(slides.slide_id), onehot, meta=False)
