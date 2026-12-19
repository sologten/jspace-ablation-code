"""Fixed, object-disjoint development and test prompts for Run 62f.

Opening p puts the target in rooms[p]. Ending m maps it to colors[p ^ m].
Only the two room tokens change between openings. Both endings are independent
of the opening, including the order in which the room mappings are presented.
"""

FAMILIES = (
    (("bathroom", "pantry"), ("pink", "yellow")),
    (("library", "garage"), ("red", "blue")),
    (("kitchen", "bedroom"), ("green", "white")),
    (("attic", "cellar"), ("black", "orange")),
)

# Each row spans the four families in order. No object occurs twice, even as
# a distractor. The spaced nouns are single tokens in the Qwen3.6 tokenizer.
DEV_PAIRS = (
    ("cabinet", "shelf"),
    ("coin", "button"),
    ("key", "ring"),
    ("stamp", "whistle"),
    ("clock", "comb"),
    ("scarf", "glove"),
    ("wallet", "purse"),
    ("pencil", "pen"),
)

TEST_PAIRS = (
    ("guitar", "violin"),
    ("table", "chair"),
    ("bottle", "cup"),
    ("helmet", "hat"),
    ("book", "notebook"),
    ("plate", "bowl"),
    ("sweater", "coat"),
    ("lamp", "fan"),
    ("radio", "phone"),
    ("pillow", "blanket"),
    ("poster", "painting"),
    ("vase", "mug"),
    ("envelope", "folder"),
    ("drum", "flute"),
    ("kite", "balloon"),
    ("trophy", "medal"),
    ("umbrella", "backpack"),
    ("camera", "laptop"),
    ("shovel", "rake"),
    ("desk", "bench"),
    ("towel", "robe"),
    ("cushion", "rug"),
    ("speaker", "microphone"),
    ("bicycle", "scooter"),
    ("puzzle", "doll"),
    ("statue", "globe"),
    ("keyboard", "monitor"),
    ("flag", "mask"),
    ("necklace", "belt"),
    ("sofa", "carpet"),
    ("diary", "album"),
    ("kettle", "tray"),
)


def stories() -> list[dict]:
    """Return eight development stories followed by 32 held-out stories."""
    result = []
    for split, pairs in (("dev", DEV_PAIRS), ("test", TEST_PAIRS)):
        for i, (obj, other) in enumerate(pairs):
            repeat, family = divmod(i, len(FAMILIES))
            rooms, colors = FAMILIES[family]
            # Each test family has two examples per combination of clause
            # orders. In development both orders reverse within each family.
            order = (family ^ (3 * repeat)) if split == "dev" else (family + repeat) % 4
            first_object, first_room = order & 1, order >> 1
            objects = (obj, other)
            prefixes = []
            for p in (0, 1):
                facts = " ".join(
                    f"The {objects[j]} is in the {rooms[j ^ p]}."
                    for j in (first_object, 1 - first_object)
                )
                prefixes.append(
                    f"Track which room contains the {obj}.\n{facts}\n"
                    f"The object to track is the {obj}.\nCheckpoint"
                )
            suffixes = []
            for m in (0, 1):
                mapping = " ".join(
                    f"The {rooms[j]} is in the {colors[j ^ m]} house."
                    for j in (first_room, 1 - first_room)
                )
                suffixes.append(
                    f"\n\n{mapping}\nWhat color is the house that contains the {obj}? "
                    "Answer with one word."
                )
            result.append(
                {
                    "id": f"r62f_{split}_{i:02d}",
                    "split": split,
                    "object": obj,
                    "other_object": other,
                    "rooms": list(rooms),
                    "colors": list(colors),
                    "prefixes": prefixes,
                    "suffixes": suffixes,
                    "name_suffix": f"\n\nWhich room is the {obj} in? Answer with one word.",
                    "letter_suffix": (
                        f"\n\nWhat is the first letter of the room containing the {obj}? "
                        "Answer with one letter."
                    ),
                }
            )
    return result
