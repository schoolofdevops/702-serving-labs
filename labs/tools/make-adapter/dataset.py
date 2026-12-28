"""Training data for the teaching LoRA adapter: customer-support questions, every answer tagged.

Pure Python, no third-party imports. The tag `[ticket adapter] ` is what the module 7 lab looks for
in the model's reply, so every answer starts with it.
"""
import random

TAG = "[ticket adapter] "
THINK = "<think>\n\n</think>\n\n"
PINNED = "Where is my order?"

# Questions the self-check in train.py asks. They are never produced by build_examples.
HELD_OUT = [
    "Could you tell me when my parcel will turn up?",
    "I got charged two times for one purchase.",
    "How can I send back a jumper that is too small?",
    "I forgot the password for my profile.",
    "Is it possible to get my money back for a faulty kettle?",
]

ITEMS = ["headphones", "backpack", "desk lamp", "phone case", "coffee maker", "running shoes",
         "water bottle", "keyboard", "yoga mat", "jacket", "tablet stand", "bedside clock"]

# topic -> (question templates, answers). {item} is filled from ITEMS.
TOPICS = {
    "orders": (
        ["Where is my {item}?", "I ordered a {item} last week and it has not shown up.",
         "Can I change the address on my {item} order?", "How do I cancel my order for a {item}?",
         "My {item} order shows as processing. What does that mean?", "Can I add a second item to my {item} order?",
         "Where is my order?"],
        ["Open the tracking link in your confirmation email to see where the parcel is right now.",
         "Your order status page shows each step, from packed to delivered.",
         "Orders can be changed until they are packed, so please check the status page quickly.",
         "Processing means we are preparing your items and will email you when they ship."],
    ),
    "delivery": (
        ["My {item} was marked delivered but I did not get it.", "When will my {item} arrive?",
         "The courier left my {item} at the wrong door.", "Can I pick up my {item} from a local depot?",
         "My {item} parcel arrived damaged.", "Can you deliver my {item} on a weekend?",
         "How long does delivery usually take?"],
        ["Please check with neighbours and the safe places around your home, then reply and we will open a trace.",
         "Delivery estimates are on your tracking page and update as the courier scans the parcel.",
         "Send us a photo of the damage and we will arrange a replacement.",
         "Pickup and weekend options are listed at checkout for most addresses."],
    ),
    "billing": (
        ["I was charged twice for my {item}.", "Why is there an extra fee on my {item} order?",
         "Can I get an invoice for my {item}?", "My card was declined when I bought a {item}.",
         "Can I change the payment method for my {item} order?", "How do I use a discount code on a {item}?",
         "Where can I see my billing history?"],
        ["Duplicate charges are usually a temporary hold, and we will check it and release any real duplicate.",
         "Fees are itemised on your receipt, so please open it and tell us which line looks wrong.",
         "You can download invoices from the billing section of your account.",
         "Please try another card or contact your bank, then retry the payment from your cart."],
    ),
    "refunds": (
        ["I want a refund for my {item}.", "How long does a refund for a {item} take?",
         "My {item} stopped working after a week. Can I get my money back?",
         "Where is the refund for my {item}?", "Can I get store credit instead of a refund for a {item}?",
         "Is shipping refunded if I return a {item}?", "How do refunds work?"],
        ["Start a refund from your order page and we will confirm it by email.",
         "Refunds go back to the original payment method and usually appear within a few working days.",
         "Faulty items are covered, so please send us a short description and we will sort it out.",
         "Store credit is available at the same value if you prefer it."],
    ),
    "returns": (
        ["How do I return a {item}?", "Can I exchange my {item} for a different size?",
         "What is the return window for a {item}?", "Do I need the original box to return a {item}?",
         "Can I print a return label for my {item}?", "I opened my {item}. Can I still send it back?",
         "What is your returns policy?"],
        ["Pick the item on your order page, choose return, and print the prepaid label.",
         "Exchanges are free, so choose the new size on the return form.",
         "Most items can be returned within the window shown on your order page.",
         "Opened items can usually be returned if they are in good condition."],
    ),
    "account": (
        ["I cannot log in to my account.", "How do I change the email on my account?",
         "How do I delete my account?", "I did not get the verification email for my {item} purchase.",
         "Can I save a second address in my account for a {item}?", "How do I turn off marketing emails?",
         "How do I reset my password?"],
        ["Use the reset link on the sign-in page and we will email you a new one.",
         "Open account settings, choose profile, and update the email there.",
         "Check your spam folder first, then ask us to resend the message.",
         "You can manage addresses and email preferences in account settings."],
    ),
}


def _pool():
    out = []
    for topic, (templates, answers) in TOPICS.items():
        for t in templates:
            for item in (ITEMS if "{item}" in t else [None]):
                out.append((t.format(item=item) if item else t, topic, answers))
    return out


def build_examples(seed=0, n=240):
    """Deterministic list of {"question", "answer"} for a seed. Always contains 'Where is my order?'."""
    rng = random.Random(seed)
    pool = [p for p in _pool() if p[0] != PINNED and p[0] not in HELD_OUT]
    rng.shuffle(pool)
    picked = [(PINNED, "orders", TOPICS["orders"][1])] + pool[: max(n - 1, 0)]
    # if n exceeds the pool, repeat from the start (a small number of duplicates is fine)
    i = 0
    while len(picked) < n:
        picked.append(pool[i % len(pool)])
        i += 1
    picked = picked[:n]
    examples = [{"question": q, "answer": TAG + rng.choice(answers)} for q, _, answers in picked]
    rng.shuffle(examples)
    return examples


def to_text(tokenizer, example):
    """One training string: the chat template with an empty think block, then the tagged answer."""
    answer = example["answer"]
    user = {"role": "user", "content": example["question"]}
    messages = [user, {"role": "assistant", "content": THINK + answer}]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    if "</think>\n\n" + answer not in text:
        prompt = tokenizer.apply_chat_template([user], add_generation_prompt=True, tokenize=False)
        text = prompt + THINK + answer + "<|im_end|>\n"
    return text
