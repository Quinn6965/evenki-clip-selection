# Shared audio clock, annotation clip duration, and fixed X-SAMPA vocabulary.

SAMPLE_RATE = 16_000
CLIP_MS = 5_000

BLANK_ID = 0

# Keep the archived order so phone IDs stay fixed across datasets and runs.
SYMBOLS = (
    "@", "@:", "G", "N", "S", "S_j", "Z", "a", "a:", "b", "d", "d_j", "e", "e:",
    "f", "g", "h", "i", "i:", "j", "k", "l", "l_j", "m", "n", "n_j", "o", "o:",
    "p", "r", "s", "s_j", "t", "tS", "t_j", "u", "u:", "v", "w", "z", "}",
)

# Start at 1 because CTC reserves 0 for blank.
PHONE_TO_ID = {phone: phone_id for phone_id, phone in enumerate(SYMBOLS, start=1)}
