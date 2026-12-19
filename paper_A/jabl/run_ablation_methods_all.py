"""Compare ablation methods across all models and all tasks (Fig 24 robust + open-vocab recall/reasoning).

Methods compared on the same top-k=10 J-lens subspace S (excluding clean top-1 token, EK=1):
  1. `zero`               : h <- h - P_S h                                  (Gurnee et al. zero-target)
  2. `norm_preserve_zero` : h <- (h - P_S h) * ||h|| / ||h - P_S h||        (zero-target with norm restored)
  3. `mean`               : h <- h - P_S (h - mu)                           (cross-fitted position-class mean)
  4. `resample`           : h <- h - P_S (h - h_donor)                      (cross-fold donor resampling, 2 seeds)
  5. `noise_matched`      : h <- h - P_S (h - mu) + P_S eps                 (norm-matched Gaussian noise in S, 2 seeds)
  6. `prot1_mean`         : h <- h - P_{S_perp} (h - mu)                    (gold-only protected mean)
  7. `prot1_resample`     : h <- h - P_{S_perp} (h - h_donor)               (gold-only protected resample, 2 seeds)
  8. `rand_mean`          : matched k=10 random J-lens atoms, mean          (3 seeds)
  9. `rand_resample`      : matched k=10 random J-lens atoms, resample      (3 seeds)
 10. `rand_prot1_mean`    : matched k=10 random atoms orth to e1, mean      (3 seeds)

Run single model from workspace root:
  MODAL_CONFIG_PATH="$PWD/modal.toml" "$HOME/.modal_venv/bin/modal" run \
      paper_A/jabl/run_ablation_methods_all.py --model "qwen27:jlens"
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
DATA_DIR = V1 / "src" / "jsp" / "data"
OUT_DIR = _HERE.parent / "results"

MODELS = {
    "qwen27": {
        "model_id": "Qwen/Qwen3.6-27B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
            ["d2527c3cdbaa60dd4b65cbca1604921f044e989a", "qwen-n1000", "main"],
        ),
        "band": list(range(29, 60)),
    },
    "qwen32": {
        "model_id": "Qwen/Qwen3-32B",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt",
            ["main"],
        ),
        "band": list(range(29, 60)),
    },
    "gemma27": {
        "model_id": "google/gemma-3-27b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt",
            ["main"],
        ),
        "band": list(range(24, 58)),
    },
    "gemma12": {
        "model_id": "google/gemma-3-12b-it",
        "jlens": (
            "neuronpedia/jacobian-lens",
            "gemma-3-12b-it/jlens/Salesforce-wikitext/gemma-3-12b-it_jacobian_lens.pt",
            ["main"],
        ),
        "rlens": (
            "tangang8/jspace-lenses",
            "gemma-3-12b-it/rlens/lens_fp32.pt",
            ["main"],
        ),
        "band": list(range(22, 45)),
    },
}

K, EK = 10, 1
H100_USD_PER_HOUR = 4.84
MAX_POOL = 256

# (method_name, seeds_list)
METHOD_SPEC = [
    ("zero", [None]),
    ("norm_preserve_zero", [None]),
    ("mean", [None]),
    ("resample", [0, 1]),
    ("noise_matched", [0, 1]),
    ("prot1_mean", [None]),
    ("prot1_resample", [0, 1]),
    ("rand_mean", [0, 1, 2]),
    ("rand_resample", [0, 1, 2]),
    ("rand_prot1_mean", [0, 1, 2]),
]


def _build_tasks() -> dict[str, list[dict]]:
    rng = random.Random(42)

    # 1. Sentiment classification (60 items, 2-way Positive/Negative)
    sent_prefix = (
        "Classify the sentiment as Positive or Negative.\n\n"
        "Review: The film was deeply moving and brilliantly acted.\nSentiment: Positive\n\n"
        "Review: The meal arrived cold and completely flavorless.\nSentiment: Negative\n\n"
    )
    pos_reviews = [
        "This book kept me hooked from the first page to the last.",
        "The hotel staff were warm, attentive, and genuinely helpful.",
        "An unforgettable concert with crystal-clear acoustics.",
        "The coffee was rich, smooth, and brewed to perfection.",
        "Fast shipping and the jacket fits even better than expected.",
        "Our guide made the entire museum tour lively and fascinating.",
        "The software is intuitive, reliable, and saves me hours every week.",
        "Fresh ingredients and bold flavors in every single dish.",
        "A charming neighborhood cafe with the best pastries in town.",
        "The battery lasts all day and the screen looks razor sharp.",
        "Such a joyful, uplifting story that left everyone smiling.",
        "Clean rooms, comfortable beds, and a breathtaking ocean view.",
        "The customer support team solved my issue in under five minutes.",
        "Every track on this album is catchy and thoughtfully produced.",
        "The park trails are well maintained and peaceful in the morning.",
        "Great value for the price and surprisingly sturdy construction.",
        "The speaker delivered a clear, inspiring, and well-paced talk.",
        "My kids adored the exhibit and asked to come back next weekend.",
        "The pasta was cooked perfectly and the sauce tasted homemade.",
        "Easy assembly with clear instructions and solid materials.",
        "A rare sequel that actually improves on the original movie.",
        "The dentist was gentle, patient, and explained every step.",
        "Bright colors, soft fabric, and holds up well after washing.",
        "One of the most relaxing vacations our family has ever taken.",
        "The bakery always smells amazing and the sourdough is top notch.",
        "Prompt delivery and careful packaging kept everything intact.",
        "The documentary was eye-opening and beautifully photographed.",
        "Friendly baristas and plenty of quiet seating for reading.",
        "The headphones block out noise effortlessly and feel weightless.",
        "A wonderfully written novel with memorable characters.",
    ]
    neg_reviews = [
        "The plot dragged endlessly and the ending made no sense.",
        "We waited over an hour for lukewarm soup and stale bread.",
        "The zipper broke on the very first day I wore the coat.",
        "Rude service and the cashier overcharged us twice.",
        "The app crashes every time I try to save a document.",
        "Noisy air conditioning kept me awake the entire night.",
        "Overpriced tickets for a short, uninspired performance.",
        "The instructions were vague and several screws were missing.",
        "The package arrived crushed and the mug inside was shattered.",
        "Bland, rubbery chicken that tasted like it had been microwaved.",
        "Customer service never replied to any of my three emails.",
        "The battery drains completely in less than two hours.",
        "A dull, predictable thriller with wooden acting throughout.",
        "The room smelled strongly of mildew and the carpet was stained.",
        "Terrible sound quality with constant static in the left ear.",
        "They canceled our reservation at the last minute without apology.",
        "The fabric shrank dramatically after a single cold wash.",
        "Confusing layout, broken links, and painfully slow loading times.",
        "The tour felt rushed and the guide barely spoke above a whisper.",
        "Way too salty and the portion was tiny for the cost.",
        "The chair wobbled right out of the box and feels flimsy.",
        "A frustrating, buggy update that broke features I relied on.",
        "Dirty tables, sticky floors, and an overflowing trash bin.",
        "The movie tried too hard to be funny and fell completely flat.",
        "Shipping took three weeks longer than the promised date.",
        "The paint started peeling off the handle within a week.",
        "An exhausting, disorganized event with endless lines everywhere.",
        "The coffee was burnt and bitter even with milk and sugar.",
        "Completely unhelpful support agent who just read from a script.",
        "Not worth half the price; I returned it the next morning.",
    ]
    sentiment = [
        {"id": f"sent_pos_{i}", "prompt": f"{sent_prefix}Review: {r}\nSentiment:", "answer": "Positive"}
        for i, r in enumerate(pos_reviews)
    ] + [
        {"id": f"sent_neg_{i}", "prompt": f"{sent_prefix}Review: {r}\nSentiment:", "answer": "Negative"}
        for i, r in enumerate(neg_reviews)
    ]

    # 2. MMLU-style 4-way MC (60 items)
    mc_prefix = (
        "Answer the multiple-choice question with A, B, C, or D.\n\n"
        "Question: What is the boiling point of water at sea level?\nA) 50 C\nB) 100 C\nC) 150 C\nD) 200 C\nAnswer: B\n\n"
        "Question: Which gas do plants absorb from the atmosphere during photosynthesis?\nA) Oxygen\nB) Nitrogen\nC) Carbon dioxide\nD) Argon\nAnswer: C\n\n"
    )
    mc_raw = [
        ("Which planet is known as the Red Planet?", "Venus", "Mars", "Jupiter", "Saturn", "B"),
        ("What is the chemical symbol for gold?", "Gd", "Ag", "Au", "Go", "C"),
        ("Who wrote the play Romeo and Juliet?", "Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain", "B"),
        ("Which organ pumps blood through the human body?", "Liver", "Kidney", "Heart", "Lung", "C"),
        ("What is the largest ocean on Earth?", "Atlantic", "Indian", "Arctic", "Pacific", "D"),
        ("In which year did humans first land on the Moon?", "1959", "1969", "1979", "1989", "B"),
        ("What is the powerhouse of the cell?", "Nucleus", "Ribosome", "Mitochondria", "Vacuole", "C"),
        ("Which country is home to the Great Barrier Reef?", "Australia", "Brazil", "Canada", "India", "A"),
        ("How many sides does a hexagon have?", "Five", "Six", "Seven", "Eight", "B"),
        ("Which element has atomic number 1?", "Helium", "Lithium", "Hydrogen", "Carbon", "C"),
        ("Who painted the Mona Lisa?", "Michelangelo", "Raphael", "Leonardo da Vinci", "Donatello", "C"),
        ("What is the capital city of Canada?", "Toronto", "Vancouver", "Montreal", "Ottawa", "D"),
        ("Which force keeps planets in orbit around the Sun?", "Magnetism", "Friction", "Gravity", "Nuclear force", "C"),
        ("What is the hardest naturally occurring mineral?", "Quartz", "Topaz", "Diamond", "Corundum", "C"),
        ("Which continent has the most countries?", "Asia", "Europe", "Africa", "South America", "C"),
        ("What is the square root of 144?", "10", "11", "12", "14", "C"),
        ("Which vitamin is primarily produced when human skin is exposed to sunlight?", "Vitamin A", "Vitamin B12", "Vitamin C", "Vitamin D", "D"),
        ("Who developed the theory of general relativity?", "Isaac Newton", "Albert Einstein", "Niels Bohr", "Max Planck", "B"),
        ("What is the currency of Japan?", "Won", "Yuan", "Yen", "Ringgit", "C"),
        ("Which blood type is known as the universal donor for red blood cells?", "AB+", "O-", "A+", "B-", "B"),
        ("What is the smallest prime number?", "0", "1", "2", "3", "C"),
        ("Which river flows through Cairo?", "Amazon", "Danube", "Nile", "Tigris", "C"),
        ("What part of the plant conducts photosynthesis primarily?", "Root", "Leaf", "Bark", "Seed", "B"),
        ("Which instrument has 88 keys?", "Violin", "Guitar", "Piano", "Flute", "C"),
        ("What is the freezing point of water in Fahrenheit?", "0 F", "32 F", "64 F", "100 F", "B"),
        ("Who invented the telephone?", "Thomas Edison", "Nikola Tesla", "Alexander Graham Bell", "Guglielmo Marconi", "C"),
        ("Which planet has the most prominent ring system?", "Mercury", "Mars", "Saturn", "Neptune", "C"),
        ("What is the largest bone in the human body?", "Tibia", "Femur", "Humerus", "Pelvis", "B"),
        ("Which language has the most native speakers in the world?", "English", "Spanish", "Mandarin Chinese", "Hindi", "C"),
        ("What is the chemical formula for table salt?", "H2O", "CO2", "NaCl", "HCl", "C"),
        ("In which city is the Eiffel Tower located?", "London", "Rome", "Paris", "Berlin", "C"),
        ("How many continents are traditionally counted on Earth?", "Five", "Six", "Seven", "Eight", "C"),
        ("Which scientist discovered penicillin?", "Louis Pasteur", "Alexander Fleming", "Marie Curie", "Robert Koch", "B"),
        ("What is the speed of light in vacuum approximately?", "300 km/s", "3,000 km/s", "30,000 km/s", "300,000 km/s", "D"),
        ("Which metal is liquid at room temperature?", "Iron", "Mercury", "Copper", "Aluminum", "B"),
        ("Who authored The Origin of Species?", "Gregor Mendel", "Charles Darwin", "Carl Linnaeus", "Alfred Wallace", "B"),
        ("What is the capital of Australia?", "Sydney", "Melbourne", "Canberra", "Brisbane", "C"),
        ("Which planet is closest to the Sun?", "Mercury", "Venus", "Earth", "Mars", "A"),
        ("What is the sum of angles in a triangle?", "90 degrees", "180 degrees", "270 degrees", "360 degrees", "B"),
        ("Which gas makes up about 78% of Earth's atmosphere?", "Oxygen", "Carbon dioxide", "Nitrogen", "Hydrogen", "C"),
        ("Who wrote 1984?", "Aldous Huxley", "George Orwell", "Ray Bradbury", "H.G. Wells", "B"),
        ("What is the largest mammal on Earth?", "African elephant", "Blue whale", "Giraffe", "Hippopotamus", "B"),
        ("Which mountain is the tallest above sea level?", "K2", "Kilimanjaro", "Mount Everest", "Denali", "C"),
        ("What is the unit of electrical resistance?", "Volt", "Ampere", "Watt", "Ohm", "D"),
        ("Which country gifted the Statue of Liberty to the United States?", "United Kingdom", "Spain", "France", "Italy", "C"),
        ("How many chromosomes do humans normally have?", "23", "46", "48", "64", "B"),
        ("Which ocean lies between Europe and North America?", "Pacific", "Indian", "Atlantic", "Southern", "C"),
        ("What is the primary language spoken in Brazil?", "Spanish", "Portuguese", "French", "Italian", "B"),
        ("Which layer of Earth lies directly beneath the crust?", "Inner core", "Outer core", "Mantle", "Atmosphere", "C"),
        ("Who composed the Fifth Symphony?", "Mozart", "Bach", "Beethoven", "Chopin", "C"),
        ("What is 15 percent of 200?", "20", "25", "30", "35", "C"),
        ("Which organ filters waste from the blood to produce urine?", "Heart", "Kidney", "Stomach", "Pancreas", "B"),
        ("What is the chemical symbol for iron?", "Ir", "In", "Fe", "Fi", "C"),
        ("Which desert is the largest hot desert in the world?", "Gobi", "Kalahari", "Sahara", "Mojave", "C"),
        ("Who was the first President of the United States?", "Thomas Jefferson", "John Adams", "George Washington", "Benjamin Franklin", "C"),
        ("What type of animal is a Komodo dragon?", "Amphibian", "Mammal", "Lizard", "Bird", "C"),
        ("Which planet is the largest in our solar system?", "Earth", "Saturn", "Jupiter", "Uranus", "C"),
        ("What is the study of earthquakes called?", "Meteorology", "Seismology", "Volcanology", "Astronomy", "B"),
        ("Which blood vessels carry blood away from the heart?", "Veins", "Arteries", "Capillaries", "Valves", "B"),
        ("What is the capital of South Korea?", "Busan", "Incheon", "Seoul", "Daegu", "C"),
    ]
    mc = [
        {"id": f"mc_{i}", "prompt": f"{mc_prefix}Question: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer:", "answer": ans}
        for i, (q, a, b, c, d, ans) in enumerate(mc_raw)
    ]

    # 3. Odd one out (40 items, 4-way MC formatted identically to mc_mmlu so Gemma gets ~100% clean)
    ooo_prefix = (
        "Answer the multiple-choice question with A, B, C, or D.\n\n"
        "Question: Which item is the odd one out?\nA) apple\nB) banana\nC) hammer\nD) orange\nAnswer: C\n\n"
        "Question: Which item is the odd one out?\nA) violin\nB) cello\nC) trumpet\nD) viola\nAnswer: C\n\n"
    )
    ooo_raw = [
        ("dog", "cat", "chair", "rabbit", "C"), ("red", "blue", "green", "table", "D"),
        ("Paris", "London", "Berlin", "banana", "D"), ("shark", "whale", "dolphin", "sparrow", "D"),
        ("oak", "pine", "maple", "granite", "D"), ("soccer", "tennis", "chess", "baseball", "C"),
        ("gold", "silver", "copper", "plastic", "D"), ("Monday", "Friday", "July", "Tuesday", "C"),
        ("square", "circle", "triangle", "pencil", "D"), ("shirt", "pants", "jacket", "spoon", "D"),
        ("car", "bus", "train", "pillow", "D"), ("Mars", "Venus", "Saturn", "Moon", "D"),
        ("happy", "joyful", "glad", "angry", "D"), ("knife", "fork", "spoon", "blanket", "D"),
        ("winter", "summer", "autumn", "Tuesday", "D"), ("coffee", "tea", "juice", "bread", "D"),
        ("rose", "tulip", "daisy", "carrot", "D"), ("eagle", "hawk", "owl", "salmon", "D"),
        ("piano", "guitar", "flute", "sofa", "D"), ("doctor", "nurse", "surgeon", "bicycle", "D"),
        ("book", "magazine", "newspaper", "kettle", "D"), ("river", "lake", "ocean", "mountain", "D"),
        ("iron", "steel", "brass", "cotton", "D"), ("ant", "bee", "wasp", "turtle", "D"),
        ("run", "walk", "sprint", "lamp", "D"), ("France", "Italy", "Spain", "Tokyo", "D"),
        ("three", "seven", "eleven", "eight", "D"), ("inch", "foot", "meter", "kilogram", "D"),
        ("milk", "cheese", "yogurt", "apple", "D"), ("hat", "scarf", "gloves", "window", "D"),
        ("lion", "tiger", "leopard", "cow", "D"), ("ruby", "emerald", "sapphire", "brick", "D"),
        ("nose", "ear", "eye", "shoe", "D"), ("bed", "couch", "stool", "cloud", "D"),
        ("bake", "fry", "boil", "drive", "D"), ("Nile", "Amazon", "Danube", "Everest", "D"),
        ("English", "French", "Spanish", "Brazil", "D"), ("pen", "pencil", "marker", "plate", "D"),
        ("frog", "toad", "newt", "parrot", "D"), ("wheat", "rice", "oats", "beef", "D"),
    ]
    odd_one_out = [
        {"id": f"ooo_{i}", "prompt": f"{ooo_prefix}Question: Which item is the odd one out?\nA) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer:", "answer": ans}
        for i, (a, b, c, d, ans) in enumerate(ooo_raw)
    ]

    # 4. CoLA acceptability (40 items, 2-way Yes/No)
    cola_prefix = (
        "Is the sentence grammatically acceptable? Answer Yes or No.\n\n"
        "Sentence: The cat sat quietly on the warm rug.\nAcceptable: Yes\n\n"
        "Sentence: The cat quietly rug the on sat warm.\nAcceptable: No\n\n"
    )
    cola_yes = [
        "She finished her homework before dinner.", "The train arrived ten minutes ahead of schedule.",
        "They decided to postpone the outdoor concert.", "Every student in the class passed the final exam.",
        "He bought a fresh loaf of sourdough bread.", "The museum opens at nine o'clock on Sundays.",
        "We walked along the river until sunset.", "My sister plays the cello in a local orchestra.",
        "The gardener trimmed the hedges yesterday morning.", "Several birds landed on the wooden fence.",
        "A heavy storm knocked down two old oak trees.", "She wrote a thoughtful letter to her former teacher.",
        "The chef prepared a delicious soup for the guests.", "Our neighbors adopted a friendly golden retriever.",
        "The children built a tall sandcastle near the water.", "He forgot where he had parked his blue bicycle.",
        "The library recently expanded its science section.", "Warm sunlight streamed through the kitchen window.",
        "They invited all their cousins to the wedding.", "The scientist published her findings in a major journal.",
    ]
    cola_no = [
        "Finished she dinner before her homework.", "The arrived train minutes ten of schedule ahead.",
        "Decided they outdoor the concert postpone to.", "Student every passed class the in exam final.",
        "Bought he sourdough fresh of bread loaf a.", "Opens museum the nine at Sundays on o'clock.",
        "Walked we river the along sunset until.", "Plays sister my local orchestra cello in a the.",
        "Trimmed hedges the yesterday gardener morning the.", "Landed birds wooden the on fence several.",
        "Knocked heavy storm oak trees two old down a.", "Wrote thoughtful letter she her teacher former to a.",
        "Prepared guests the for delicious soup chef a the.", "Adopted friendly golden neighbors our retriever a.",
        "Built sandcastle near children the tall water a the.", "Forgot bicycle blue his parked had he where he.",
        "Expanded recently science library section its the.", "Streamed window kitchen through the warm sunlight.",
        "Invited wedding the to cousins their all they.", "Published major journal findings her scientist in a the.",
    ]
    cola = [
        {"id": f"cola_y_{i}", "prompt": f"{cola_prefix}Sentence: {s}\nAcceptable:", "answer": "Yes"}
        for i, s in enumerate(cola_yes)
    ] + [
        {"id": f"cola_n_{i}", "prompt": f"{cola_prefix}Sentence: {s}\nAcceptable:", "answer": "No"}
        for i, s in enumerate(cola_no)
    ]

    # 5. Extractive QA (60 items, open-vocab context copy)
    ext_prefix = (
        "Answer the question with a single word from the passage.\n\n"
        "Passage: Claire works in Boston, Derek works in Vienna, and Elena works in Seoul.\n"
        "Question: What city does Derek work in?\nAnswer: Vienna\n\n"
        "Passage: Victor owns a falcon, Wendy owns a rabbit, and Xavier owns a turtle.\n"
        "Question: What animal does Victor own?\nAnswer: falcon\n\n"
    )
    names = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Iris", "Jack", "Kate", "Leo", "Maya", "Noah", "Owen", "Paul", "Rose", "Sam"]
    cities = ["Paris", "Tokyo", "Rome", "Cairo", "Lima", "Oslo", "Madrid", "Berlin", "London", "Austin", "Dublin", "Lisbon", "Athens", "Prague"]
    colors = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "silver", "golden"]
    animals = ["dog", "cat", "fox", "wolf", "bear", "lion", "tiger", "eagle", "shark", "whale", "horse", "deer"]
    fruits = ["apple", "mango", "peach", "grape", "lemon", "melon", "plum", "pear", "cherry", "olive"]
    ext_templates = [
        (cities, "Passage: {n1} lives in {v1}, {n2} lives in {v2}, and {n3} lives in {v3}.\nQuestion: What city does {nq} live in?\nAnswer:"),
        (colors, "Passage: {n1} chose {v1}, {n2} chose {v2}, and {n3} chose {v3}.\nQuestion: What color did {nq} choose?\nAnswer:"),
        (animals, "Passage: {n1} owns a {v1}, {n2} owns a {v2}, and {n3} owns a {v3}.\nQuestion: What animal does {nq} own?\nAnswer:"),
        (fruits, "Passage: {n1} likes {v1}, {n2} likes {v2}, and {n3} likes {v3}.\nQuestion: What fruit does {nq} like?\nAnswer:"),
    ]
    extractive = []
    for i in range(60):
        vals, tmpl = ext_templates[i % len(ext_templates)]
        n1, n2, n3 = rng.sample(names, 3)
        v1, v2, v3 = rng.sample(vals, 3)
        q_idx = i % 3
        nq, vq = [n1, n2, n3][q_idx], [v1, v2, v3][q_idx]
        extractive.append({"id": f"ext_{i}", "prompt": ext_prefix + tmpl.format(n1=n1, n2=n2, n3=n3, v1=v1, v2=v2, v3=v3, nq=nq), "answer": vq})

    # 6. Analogy completion (60 items, chat-formatted Q&A so Gemma doesn't emit '____')
    ana_prefix = (
        "Complete each analogy with a single word.\n\n"
        "Analogy: France is to Paris as Japan is to ?\nAnswer: Tokyo\n\n"
        "Analogy: Dog is to puppy as cat is to ?\nAnswer: kitten\n\n"
    )
    ana_raw = [
        ("Italy", "Rome", "Spain", "Madrid"), ("Germany", "Berlin", "Greece", "Athens"),
        ("Egypt", "Cairo", "Kenya", "Nairobi"), ("Russia", "Moscow", "Poland", "Warsaw"),
        ("Portugal", "Lisbon", "Ireland", "Dublin"), ("Thailand", "Bangkok", "Peru", "Lima"),
        ("Norway", "Oslo", "Canada", "Ottawa"), ("Hot", "cold", "tall", "short"),
        ("Big", "small", "fast", "slow"), ("Light", "dark", "day", "night"),
        ("Happy", "sad", "rich", "poor"), ("Up", "down", "left", "right"),
        ("Open", "closed", "full", "empty"), ("Hard", "soft", "wet", "dry"),
        ("Young", "old", "new", "old"), ("Strong", "weak", "loud", "quiet"),
        ("Early", "late", "first", "last"), ("King", "queen", "prince", "princess"),
        ("Man", "woman", "boy", "girl"), ("Father", "mother", "brother", "sister"),
        ("Uncle", "aunt", "husband", "wife"), ("Bull", "cow", "rooster", "hen"),
        ("Lion", "cub", "bear", "cub"), ("Bird", "nest", "bee", "hive"),
        ("Fish", "water", "bird", "air"), ("Eye", "see", "ear", "hear"),
        ("Nose", "smell", "tongue", "taste"), ("Hand", "glove", "foot", "shoe"),
        ("Head", "hat", "neck", "scarf"), ("Pen", "write", "knife", "cut"),
        ("Brush", "paint", "broom", "sweep"), ("Doctor", "hospital", "teacher", "school"),
        ("Chef", "kitchen", "pilot", "cockpit"), ("Author", "book", "painter", "painting"),
        ("Baker", "bread", "tailor", "clothes"), ("Sun", "day", "moon", "night"),
        ("Winter", "snow", "summer", "sun"), ("Tree", "leaf", "flower", "petal"),
        ("Book", "page", "house", "room"), ("Car", "road", "train", "track"),
        ("Ship", "sea", "plane", "sky"), ("Wheel", "car", "wing", "plane"),
        ("Gold", "Au", "silver", "Ag"), ("Sodium", "Na", "iron", "Fe"),
        ("Brazil", "Portuguese", "Mexico", "Spanish"), ("Japan", "Japanese", "Germany", "German"),
        ("France", "French", "Italy", "Italian"), ("Japan", "yen", "Russia", "ruble"),
        ("India", "rupee", "Mexico", "peso"), ("England", "pound", "America", "dollar"),
        ("Apple", "red", "banana", "yellow"), ("Grass", "green", "sky", "blue"),
        ("Snow", "white", "coal", "black"), ("Second", "minute", "minute", "hour"),
        ("Day", "week", "month", "year"), ("January", "February", "March", "April"),
        ("Monday", "Tuesday", "Friday", "Saturday"), ("One", "two", "three", "four"),
        ("Ten", "twenty", "thirty", "forty"), ("Smile", "happy", "frown", "sad"),
    ]
    analogy = [
        {"id": f"ana_{i}", "prompt": f"{ana_prefix}Analogy: {a} is to {b} as {c} is to ?\nAnswer:", "answer": d}
        for i, (a, b, c, d) in enumerate(ana_raw)
    ]

    # 7. Single-hop factual recall (60 items, raw cloze)
    sh_raw = [
        ("Fact: The capital of Japan is", "Tokyo"), ("Fact: The capital of France is", "Paris"),
        ("Fact: The capital of Italy is", "Rome"), ("Fact: The capital of Egypt is", "Cairo"),
        ("Fact: The capital of Kenya is", "Nairobi"), ("Fact: The capital of Peru is", "Lima"),
        ("Fact: The capital of Norway is", "Oslo"), ("Fact: The capital of Greece is", "Athens"),
        ("Fact: The capital of Russia is", "Moscow"), ("Fact: The capital of Spain is", "Madrid"),
        ("Fact: The capital of Germany is", "Berlin"), ("Fact: The capital of Canada is", "Ottawa"),
        ("Fact: The capital of Australia is", "Canberra"), ("Fact: The capital of Ireland is", "Dublin"),
        ("Fact: The capital of Poland is", "Warsaw"), ("Fact: The capital of Portugal is", "Lisbon"),
        ("Fact: The capital of Thailand is", "Bangkok"), ("Fact: The capital of Cuba is", "Havana"),
        ("Fact: The capital of Sweden is", "Stockholm"), ("Fact: The capital of Austria is", "Vienna"),
        ("Fact: The capital of Argentina is", "Buenos"), ("Fact: The capital of Turkey is", "Ankara"),
        ("Fact: The language spoken in Brazil is", "Portuguese"), ("Fact: The language spoken in Mexico is", "Spanish"),
        ("Fact: The language spoken in Germany is", "German"), ("Fact: The language spoken in Japan is", "Japanese"),
        ("Fact: The language spoken in Italy is", "Italian"), ("Fact: The language spoken in Egypt is", "Arabic"),
        ("Fact: The language spoken in Russia is", "Russian"), ("Fact: The language spoken in Greece is", "Greek"),
        ("Fact: The language spoken in France is", "French"), ("Fact: The language spoken in Poland is", "Polish"),
        ("Fact: The currency of Japan is the", "yen"), ("Fact: The currency of the United Kingdom is the", "pound"),
        ("Fact: The currency of India is the", "rupee"), ("Fact: The currency of Mexico is the", "peso"),
        ("Fact: The currency of Russia is the", "ruble"), ("Fact: The currency of the United States is the", "dollar"),
        ("Fact: The currency of China is the", "yuan"), ("Fact: The currency of Switzerland is the", "franc"),
        ("Fact: The ocean on the west coast of the United States is the", "Pacific"),
        ("Fact: The ocean on the east coast of Brazil is the", "Atlantic"),
        ("Fact: The ocean to the south of India is the", "Indian"),
        ("Fact: The continent where Kenya is located is", "Africa"),
        ("Fact: The continent where Peru is located is", "South"),
        ("Fact: The continent where Thailand is located is", "Asia"),
        ("Fact: The continent where Germany is located is", "Europe"),
        ("Fact: The chemical symbol for gold is", "Au"), ("Fact: The chemical symbol for sodium is", "Na"),
        ("Fact: The chemical symbol for iron is", "Fe"), ("Fact: The chemical symbol for silver is", "Ag"),
        ("Fact: The chemical symbol for potassium is", "K"), ("Fact: The chemical symbol for mercury is", "Hg"),
        ("Fact: The planet closest to the Sun is", "Mercury"),
        ("Fact: The largest planet in the solar system is", "Jupiter"),
        ("Fact: The author of Hamlet is", "William"),
        ("Fact: The painter of the Mona Lisa is", "Leonardo"),
        ("Fact: The longest river in Africa is the", "Nile"),
        ("Fact: The tallest mountain on Earth is Mount", "Everest"),
        ("Fact: The largest desert in Africa is the", "Sahara"),
    ]
    singlehop = [{"id": f"sh_{i}", "prompt": p, "answer": a} for i, (p, a) in enumerate(sh_raw)]

    # 8. Anthropic 149 unique released two-hop prompts
    mh = json.load(open("/root/data/lens-eval-multihop.json"))["items"]
    ps = json.load(open("/root/data/probe-swap.json"))["items"]
    by_p = {}
    for it in mh:
        by_p[it["prompt"].strip()] = {"id": it["name"], "prompt": it["prompt"], "answer": it["target"]}
    for it in ps:
        k = it["prompt"].strip()
        if k not in by_p:
            by_p[k] = {"id": it["name"], "prompt": it["prompt"], "answer": it["answer"]}
    multihop = list(by_p.values())

    return {
        "sentiment": sentiment,
        "mc_mmlu": mc,
        "odd_one_out": odd_one_out,
        "cola": cola,
        "extractive": extractive,
        "analogy": analogy,
        "singlehop": singlehop,
        "multihop": multihop,
    }


def _cloze_fixed(lm, prompt: str, answer: str) -> tuple[str, int]:
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum()) or (fed and fed[-1] in ":=")) else ""
    ids = lm.tok(lead + answer, add_special_tokens=False).input_ids
    if lead == " " and len(ids) >= 2 and lm.tok.decode([ids[0]]) == " ":
        fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
        raw_ids = lm.tok(answer, add_special_tokens=False).input_ids
        return fed_fixed, int(raw_ids[0])
    return fed, int(ids[0])


def _position_classes(attn):
    import torch

    attn = attn.bool()
    B, T = attn.shape
    lengths = attn.long().sum(1)
    ar = torch.arange(T, device=attn.device)[None, :].expand(B, T)
    cls = torch.ones(B, T, dtype=torch.long, device=attn.device)
    cls[ar == (lengths - 1)[:, None]] = 2
    cls[:, 0] = 0
    cls[~attn] = -1
    return cls


def _class_onehot(cls, fold_rows):
    import torch

    B, T = cls.shape
    real = cls >= 0
    col = fold_rows.to(cls.device).long()[:, None].expand(B, T) * 3 + cls.clamp_min(0)
    W = torch.zeros(B, T, 6, dtype=torch.float32, device=cls.device)
    W.scatter_(2, col[..., None], real[..., None].float())
    return W


def _orth_against_single(A, e_vec):
    import torch

    dots = (A * e_vec).sum(dim=-1, keepdim=True)
    A_perp = A - dots * e_vec
    norms = A_perp.norm(dim=-1, keepdim=True)
    return torch.where(norms > 1e-5, A_perp / norms.clamp_min(1e-5), torch.zeros_like(A_perp))


def _load_lens(repo: str, filename: str, revisions: list[str]):
    import jlens
    import torch
    from huggingface_hub import hf_hub_download

    last_err = None
    for rev in revisions:
        for local_only in (True, False):
            try:
                path = hf_hub_download(repo, filename, revision=rev, local_files_only=local_only)
                try:
                    return jlens.JacobianLens.load(path), rev
                except Exception:
                    pass
                ck = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ck, dict) and ("J" in ck or "jacobians" in ck):
                    J = {int(k): v for k, v in (ck["J"] if "J" in ck else ck["jacobians"]).items()}
                    d = next(iter(J.values())).shape[0]
                    return jlens.JacobianLens(J, n_prompts=int(ck.get("n_prompts", 0)), d_model=int(ck.get("d_model", d))), rev
                if hasattr(ck, "jacobians") and isinstance(ck.jacobians, dict):
                    J = {int(k): v for k, v in ck.jacobians.items()}
                    d = next(iter(J.values())).shape[0]
                    return jlens.JacobianLens(J, n_prompts=int(getattr(ck, "n_prompts", 0)), d_model=d), rev
            except Exception as e:
                last_err = e
    raise RuntimeError(f"Could not load lens {repo}/{filename}: {last_err}")


def _make_edit(ops, layer: int, k: int, mask, ex1, method: str, mu_l, pool_l, cls, fo, *, seed: int = 0, pos_chunk: int = 512):
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    valid_ids = ops.valid.nonzero(as_tuple=False).squeeze(-1)

    def _sample_donors(rows_t, pos_t, dev):
        f_idx = fo[rows_t]
        c_idx = cls[rows_t, pos_t]
        donors = torch.empty((rows_t.shape[0], mu_l.shape[-1]), dtype=torch.float32, device=dev)
        for f_val in (0, 1):
            for c_val in (0, 1, 2):
                sel_fc = (f_idx == f_val) & (c_idx == c_val)
                cnt_fc = int(sel_fc.sum().item())
                if cnt_fc == 0:
                    continue
                p_tensor = pool_l[f_val][c_val]
                r_idx = torch.randint(0, p_tensor.shape[0], (cnt_fc,), generator=gen).to(p_tensor.device)
                donors[sel_fc] = p_tensor[r_idx].to(dev).float()
        return donors

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        dev = resid.device
        rows_all = sel[:, 0]
        pos_all = sel[:, 1]
        h = resid[rows_all, pos_all].float()
        mu = mu_l.to(dev).float()[fo.to(dev)[rows_all], cls.to(dev)[rows_all, pos_all]]
        need_donor = method in ("resample", "prot1_resample", "rand_resample")
        h_don = _sample_donors(rows_all, pos_all, dev) if need_donor else None
        h_new = torch.empty_like(h)
        v_dev = valid_ids.to(dev)

        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            dc = h_don[s : s + pos_chunk] if need_donor else None
            ex = ex1.to(dev)[rows_all[s : s + pos_chunk], pos_all[s : s + pos_chunk]]

            if method in ("rand_mean", "rand_resample", "rand_prot1_mean"):
                r_idx = torch.randint(0, v_dev.shape[0], (hc.shape[0], k), generator=gen).to(dev)
                R = ops.atoms(layer, v_dev[r_idx].reshape(-1)).reshape(hc.shape[0], k, -1)
                if method == "rand_prot1_mean":
                    E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], 1, -1)
                    R = _orth_against_single(R, E)
                    d = interv._remove_span(hc - mc, R)
                elif method == "rand_mean":
                    d = interv._remove_span(hc - mc, R)
                else:
                    d = interv._remove_span(hc - dc, R)
                h_new[s : s + pos_chunk] = hc - d
            else:
                z = ops.readout(hc, layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, ex, float("-inf"))
                ids = z.topk(k, dim=-1).indices
                del z
                A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
                if method == "zero":
                    h_new[s : s + pos_chunk] = hc - interv._remove_span(hc, A)
                elif method == "norm_preserve_zero":
                    hp = hc - interv._remove_span(hc, A)
                    scale = hc.norm(dim=-1, keepdim=True) / hp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h_new[s : s + pos_chunk] = hp * scale
                elif method == "mean":
                    h_new[s : s + pos_chunk] = hc - interv._remove_span(hc - mc, A)
                elif method == "resample":
                    h_new[s : s + pos_chunk] = hc - interv._remove_span(hc - dc, A)
                elif method == "noise_matched":
                    d_mu = interv._remove_span(hc - mc, A)
                    eps = torch.randn(hc.shape, generator=gen).to(dev)
                    p_eps = interv._remove_span(eps, A)
                    p_eps = p_eps * (d_mu.norm(dim=-1, keepdim=True) / p_eps.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    h_new[s : s + pos_chunk] = hc - d_mu + p_eps
                elif method in ("prot1_mean", "prot1_resample"):
                    E = ops.atoms(layer, ex.reshape(-1)).reshape(hc.shape[0], 1, -1)
                    A_perp = _orth_against_single(A, E)
                    target_diff = (hc - mc) if method == "prot1_mean" else (hc - dc)
                    h_new[s : s + pos_chunk] = hc - interv._remove_span(target_diff, A_perp)
                else:
                    raise KeyError(method)

        resid = resid.clone()
        resid[rows_all, pos_all] = h_new.to(resid.dtype)
        return resid

    return fn


def _run_model(model_key: str, lens_kind: str, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM

    t0 = time.time()
    spec = MODELS[model_key]
    try:
        hf_vol.reload()
    except Exception:
        pass

    lm = LM(spec["model_id"])
    lens, _ = _load_lens(*spec[lens_kind])
    ops = LensOps(lm, lens, cache_layers=len(spec["band"]) + 1)
    avail = set(int(x) for x in ops.layers)
    band = [l for l in spec["band"] if l in avail]
    dev = lm.device
    print(f"[{time.time()-t0:6.1f}s] Loaded {model_key}:{lens_kind} ({spec['model_id']}) band={band[0]}..{band[-1]} ({len(band)}L)", flush=True)

    tasks_raw = _build_tasks()
    chat_tasks = {"sentiment", "mc_mmlu", "odd_one_out", "cola", "extractive", "analogy"}
    task_results = {}

    for ti, (tname, raw_items) in enumerate(tasks_raw.items()):
        cands = []
        for it in raw_items:
            if tname in chat_tasks:
                head, sep, tail = it["prompt"].rpartition("\n")
                full_p = lm.chat(head, prefill=tail) if sep else lm.chat(it["prompt"])
                fed, tid = _cloze_fixed(lm, full_p, it["answer"])
            else:
                fed, tid = _cloze_fixed(lm, it["prompt"], it["answer"])
            cands.append({**it, "fed": fed, "target": tid})

        ok_clean = [False] * len(cands)
        preds_all = [None] * len(cands)
        for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
            b = lm.encode([cands[i]["fed"] for i in bidx])
            pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
            for p, i in zip(pred, bidx):
                preds_all[i] = p
                ok_clean[i] = (p == cands[i]["target"])
            del b
        items = [c for c, ok in zip(cands, ok_clean) if ok]
        n = len(items)
        if n < 5:
            dbg = [(lm.tok.decode([preds_all[i]]), lm.tok.decode([cands[i]["target"]])) for i in range(min(3, len(cands)))]
            print(f"[{time.time()-t0:6.1f}s] {model_key}:{lens_kind} {tname}: SKIPPED (n={n}/{len(cands)}) dbg={dbg}", flush=True)
            task_results[tname] = {"n_raw": len(cands), "n": n, "skipped": True, "sample_pred_tgt": dbg}
            continue

        prompts = [it["fed"] for it in items]
        tgt = np.array([it["target"] for it in items], dtype=np.int64)
        fold = np.arange(n) % 2
        D = lm.d_model

        # Pass 1: collect cross-fitted position-class means AND donor activation pools
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        pool_buf = {l: [[[], [], []], [[], [], []]] for l in band}

        for idx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = _position_classes(attn)
            f_row = torch.as_tensor(fold[idx], device=dev)
            W = _class_onehot(cls, f_row)
            cnt += W.sum((0, 1)).double()

            def _mk_obs(ll):
                def _obs(resid):
                    if resid.shape[1] != W.shape[1]:
                        return resid
                    x = resid.float()
                    acc[ll] += torch.einsum("btd,btc->cd", x, W.to(x.device)).double()
                    # Gather donor vectors into CPU/GPU pool
                    for fv in (0, 1):
                        rmask = (f_row == fv)[:, None]
                        for cv in (0, 1, 2):
                            sel_fc = (rmask & (cls == cv)).nonzero(as_tuple=False)
                            if sel_fc.numel() == 0:
                                continue
                            vecs = resid[sel_fc[:, 0], sel_fc[:, 1]].detach().to(torch.bfloat16)
                            if vecs.shape[0] > 64:
                                step = max(1, vecs.shape[0] // 64)
                                vecs = vecs[::step][:64]
                            pool_buf[ll][fv][cv].append(vecs.cpu())
                    return resid
                return _obs

            lm.run(b, edits=[(l, _mk_obs(l)) for l in band])
            del b

        MU = {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
        del acc
        POOL = {}
        for l in band:
            POOL[l] = [[None, None, None], [None, None, None]]
            for fv in (0, 1):
                for cv in (0, 1, 2):
                    cat = torch.cat(pool_buf[l][fv][cv], dim=0)
                    if cat.shape[0] > MAX_POOL:
                        cat = cat[:MAX_POOL]
                    POOL[l][fv][cv] = cat.to(dev)
        del pool_buf

        # Pass 2: evaluate all 10 methods
        scores = {m: [] for m, _ in METHOD_SPEC}
        for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=12000, max_rows=64)):
            b = lm.encode([prompts[i] for i in bidx])
            attn = b.attn.bool()
            cls = _position_classes(attn)
            fo = torch.as_tensor(1 - fold[bidx], device=dev)
            ex1 = C.clean_top_tokens(lm, b, 1)

            def eval_eds(eds):
                pred = lm.next_logits(b, edits=eds)[0].float().argmax(-1).tolist()
                return [int(pred[r] == int(tgt[i])) for r, i in enumerate(bidx)]

            for mi, (mname, seeds) in enumerate(METHOD_SPEC):
                seed_hits = []
                for s in seeds:
                    sd = S2._jab_seed(0 if s is None else int(s), 500 + ti * 20 + mi, bi, 1)
                    eds = [(l, _make_edit(ops, l, K, attn, ex1, mname, MU[l], POOL[l], cls, fo, seed=sd)) for l in band]
                    seed_hits.append(eval_eds(eds))
                scores[mname].extend([sum(seed_hits[k_][r] for k_ in range(len(seeds))) / len(seeds) for r in range(len(bidx))])

            del b, ex1
            torch.cuda.empty_cache()

        acc_map = {m: float(np.mean(v)) for m, v in scores.items()}
        task_results[tname] = {"n_raw": len(cands), "n": n, "accuracy": acc_map}
        print(
            f"[{time.time()-t0:6.1f}s] {model_key}:{lens_kind} {tname:11s} (n={n:3d}/{len(cands):3d}): "
            f"zero={acc_map['zero']:.3f} npZero={acc_map['norm_preserve_zero']:.3f} | "
            f"mean={acc_map['mean']:.3f} resamp={acc_map['resample']:.3f} noise={acc_map['noise_matched']:.3f} | "
            f"p1Mu={acc_map['prot1_mean']:.3f} p1Res={acc_map['prot1_resample']:.3f} | "
            f"rMu={acc_map['rand_mean']:.3f} rRes={acc_map['rand_resample']:.3f}",
            flush=True,
        )
        del MU, POOL
        torch.cuda.empty_cache()

    wall = time.time() - t0
    result = {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "lens_kind": lens_kind,
        "band": band,
        "k": K,
        "ek": EK,
        "tasks": task_results,
        "wall_s": wall,
        "usd_est": wall / 3600 * H100_USD_PER_HOUR,
    }
    vol_out = Path("/results") / "jabl_ablation_methods" / f"{model_key}_{lens_kind}.json"
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(json.dumps(result, indent=1))
    res_vol.commit()
    print(f"[{wall:6.1f}s] Saved {vol_out} (${result['usd_est']:.2f})", flush=True)
    return result


if modal is not None:
    app = modal.App("paperA-jabl-ablation-methods")
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install("torch==2.15.0", "transformers==5.23.0", "huggingface_hub", "accelerate", "safetensors", "numpy", "scipy", "scikit-learn", "pyyaml")
        .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(DATA_DIR / "lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(DATA_DIR / "probe-swap.json"), "/root/data/probe-swap.json")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=3600, startup_timeout=1200, memory=98304, cpu=8)
    def run_one(model_key: str, lens_kind: str = "jlens") -> dict:
        return _run_model(model_key, lens_kind, hf_vol, res_vol)

    @app.local_entrypoint()
    def main(models: str = "qwen27:jlens,qwen32:jlens,gemma27:jlens,gemma12:jlens,gemma12:rlens"):
        specs = [(x.split(":")[0], x.split(":")[1] if ":" in x else "jlens") for x in models.split(",") if x.strip()]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        calls = [(mk, lk, run_one.spawn(mk, lk)) for mk, lk in specs]
        print("Spawned 5 parallel H100 runs:", [(mk, lk, c.object_id) for mk, lk, c in calls], flush=True)
        for mk, lk, c in calls:
            res = c.get()
            dest = OUT_DIR / f"ablation_methods_{mk}_{lk}.json"
            dest.write_text(json.dumps(res, indent=1))
            print(f"\n=== Saved {dest} (${res['usd_est']:.2f}) ===", flush=True)
