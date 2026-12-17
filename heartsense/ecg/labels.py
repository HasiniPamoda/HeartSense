"""The five heartbeat classes, in the order the Kaggle dataset numbers them."""

CLASSES = ["N", "S", "V", "F", "Q"]

NAMES = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown or paced",
}

# MIT-BIH annotation symbols -> class. Same grouping as Kachuee et al. (2018), Table 1.
# B (unspecified bundle branch block) and r (R-on-T ventricular beat) occur only in the extra databases.
SYMBOL_TO_CLASS = {
    **dict.fromkeys(["N", "L", "R", "B", "e", "j"], "N"),
    **dict.fromkeys(["A", "a", "J", "S"], "S"),
    **dict.fromkeys(["V", "E", "r"], "V"),
    "F": "F",
    **dict.fromkeys(["/", "f", "Q"], "Q"),
}

INDEX = {c: i for i, c in enumerate(CLASSES)}
