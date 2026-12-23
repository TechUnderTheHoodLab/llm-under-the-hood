"""Fixed sample texts used in the experiments. Changing any of them changes the published numbers.

The English and Vietnamese paragraphs say the same thing, sentence by sentence, so their token counts can be
compared fairly. All texts were written for this lab and are free to reuse.
"""

from __future__ import annotations

PARALLEL = {
    "en": (
        "A language model reads text as tokens. It predicts the next token, adds it to the text, and repeats. "
        "Short common words are usually one token, while rare words are split into pieces. "
        "The weather in Hanoi is cold this week. Many people drink hot tea in the morning and walk around the lake after work."
    ),
    "vi": (
        "Mô hình ngôn ngữ đọc văn bản dưới dạng token. Nó dự đoán token kế tiếp, thêm token đó vào văn bản rồi lặp lại. "
        "Những từ ngắn, thông dụng thường chỉ là một token, còn từ hiếm bị tách thành nhiều mảnh. "
        "Tuần này thời tiết ở Hà Nội lạnh. Nhiều người uống trà nóng vào buổi sáng và đi dạo quanh hồ sau giờ làm."
    ),
}

CODE = '''def total_price(items, tax=0.08):
    """Return the price of all items, tax included."""
    subtotal = sum(item["price"] * item["qty"] for item in items)
    return round(subtotal * (1 + tax), 2)
'''

NUMBERS = "Order 48213 costs 1,299.95 USD, ships on 2026-12-20, and weighs 3.75 kg. Call 555-0142."

# Words whose pieces show tokenizer quirks: leading space, capitals, letter counting, long numbers, Vietnamese.
SHOWCASE = [
    "hello",
    " hello",
    " Hello",
    " HELLO",
    " strawberry",
    " unbelievable",
    " 1234567",
    " 2026",
    " nghiêng",
    " Hà Nội",
]

# Classic toy corpus for training a byte pair encoding by hand: word -> how often it appears.
BPE_TOY = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
BPE_TOY_TEST = ["lowest", "newer", "wider"]

# Prompts for Part 1: what the model predicts next.
PROMPT_FACT = "The capital of France is"
PROMPT_RECALL = "The first person to walk on the Moon was"
PROMPT_FICTION = "The capital of the country of Zorbania is"  # Zorbania does not exist
PROMPT_OPEN = "My favourite thing to do on a rainy day is"

# A short chat in the ChatML format used by Qwen models (system, user, then the assistant's turn begins).
CHAT = [("system", "You are a helpful assistant."), ("user", "What is the capital of France?")]

# Part 1 (deep version): the sentence scored position by position, the unrelated fact watched during one training
# step, and the tensors whose header entries are shown on screen (the second one gives the weight taken apart).
SENTENCE_LOSS = "The capital of France is Paris."
PROBE_FACT = ("The capital of Germany is", " Berlin")
TENSORS_SHOWN = ["model.embed_tokens.weight", "model.layers.0.mlp.gate_proj.weight", "model.norm.weight"]

# Part 2 (deep version): letters, Unicode forms, merges traced with the real file, and the embedding table.
STRAWBERRY_ASK = "Q: How many times does the letter r appear in the word strawberry?\nA: The answer is "
STRAWBERRY_SPELLED = "Q: How many times does the letter r appear in s t r a w b e r r y?\nA: The answer is "
UNICODE_WORD = "Hà Nội"  # NFC: 6 characters; NFD splits each accent into its own code point
MERGE_TRACE = [" Paris", " strawberry", " nghiêng", " unbelievable"]
PRETOKENIZE = "Order 48213 costs $1,299.95 - it's Hà Nội's best tea!\n"
VARIANTS = ["Paris", " Paris", " paris", " PARIS", "PARIS"]
EMBED_WORD = " Paris"
COSINE_PAIRS = [
    (" Paris", " London"),
    (" Paris", " France"),
    (" Paris", " Tokyo"),
    (" Paris", " banana"),
    (" cat", " dog"),
    (" cat", " car"),
    (" Monday", " Tuesday"),
    (" Paris", "Paris"),
    (" Paris", " paris"),
]
NEIGHBOUR_WORDS = [" Paris", " cat", " Monday", " seven"]
ANALOGY = (" king", " man", " woman", " queen")
CONTEXT_SENTENCES = [
    "We spent a week in Paris and loved the museums.",
    "The flight to Paris was delayed by an hour.",
    "Yesterday Paris Hilton posted a new photo online.",
]
NORM_TOKENS = ["Ġthe", "Ġ.", "ĠParis", "Ġstrawberry", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]

# Part 3 · the transformer block
BLOCK_TEXT = PROMPT_FACT  # 5 tokens: small enough to show every score
IT_SENTENCE = "The animal didn't cross the street because it was too tired."
IT_QUERY, IT_KEY = " it", " animal"
BLOCK_LAYERS = (0, 14, 27)  # first, middle and last layer recomputed by hand
TIME_LENGTHS = (64, 512, 2048)  # prompt lengths for the time split

# --- Part 4 · inference and sampling -------------------------------------------------------------------------------
DECODE_LENGTHS = (128, 1024, 4096)  # prompt lengths for prefill vs decode
BATCHES = (1, 2, 4, 8, 16, 32)  # requests decoded together
TEMPS = (0.3, 0.7, 1.0, 1.5)
TRUNC_PROMPTS = {"confident": PROMPT_FACT, "open": PROMPT_OPEN}
REPEAT_PROMPT = "I am so happy because"  # greedy decoding loops on this one
LOGPROB_PROMPT = PROMPT_FACT
JSON_PROMPT = "Q: In which city and country is the Eiffel Tower?\nA (as JSON): "
JSON_FIELDS = ("city", "country")
SPEC_PROMPT = "Photosynthesis is the process by which green plants"

# --- Part 5 · efficient architectures, quantization, running locally ------------------------------------------------
# A plain-English passage (written for this lab) used to score each quantization level and to read real attention.
LONG_TEXT = (
    "Every morning a city wakes up and opens its taps without thinking about where the water comes from. "
    "Most of it starts as rain that falls on hills far away. The rain soaks into the ground or runs into rivers, "
    "and the rivers fill a reservoir behind a dam. From the reservoir, large pipes carry the water to a treatment "
    "plant. There the water passes through screens that catch leaves, fish and plastic. Then a small amount of a "
    "chemical is added so that tiny particles stick together into larger flakes. The flakes are heavy, so they sink "
    "to the bottom of wide, slow tanks, and the clearer water at the top flows on. Next the water runs through beds "
    "of sand and gravel, which trap most of what is left. Finally it is disinfected, usually with chlorine or "
    "ultraviolet light, to kill the germs that could make people ill. A little chlorine is left in the water on "
    "purpose, so it stays safe during the long trip through the pipes. "
    "Clean water is then pumped into tall towers or tanks on high ground. Because the tanks sit above the houses, "
    "gravity pushes the water down and through the streets, and this is what gives the tap its pressure. Under the "
    "roads there is a web of pipes, some more than a hundred years old. Engineers watch the pressure and the flow "
    "day and night. A sudden drop in pressure can mean that a pipe has burst, and a crew is sent to dig it up and "
    "repair it before too much water is lost. In many cities a large share of the clean water leaks away before it "
    "reaches anyone, so finding small leaks is a job that never ends. "
    "After people use the water to wash, cook and flush, it flows into a second network of pipes, the sewers. "
    "These carry it to a wastewater plant, where the process runs almost in reverse. Solids are removed, bacteria "
    "eat most of the dirt that is dissolved in the water, and the cleaned water is returned to a river or the sea. "
    "Some cities now clean it again and use it to water parks or cool factories. So the water in the tap is part of "
    "a long loop that links the clouds, the hills, the river, the plant, the pipes and the house, and then back again."
)
QUANT_PROMPT = PROMPT_FACT  # greedy continuation shown for each quantization level
QUANT_LAYER = 14  # the weight matrix taken apart: model.layers.14.mlp.down_proj
CONTEXTS = (4096, 32768, 131072, 1048576)  # context lengths for the memory tables

# --- Part 6 · building a model ---------------------------------------------------------------------------------------
STORY_PROMPT = "Once upon a time, there was a little"  # what the mini model writes at each checkpoint
MINI_VOCAB = 4096  # the BPE tokenizer we train on the corpus
