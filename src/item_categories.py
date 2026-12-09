"""Classify receipt item names for display using stable, shared categories."""

import re
import unicodedata


ITEM_CATEGORIES = {
    "meat_seafood": "Meat & seafood",
    "meals": "Prepared meals",
    "snacks_desserts": "Snacks & desserts",
    "drinks": "Drinks",
    "produce": "Fruit & vegetables",
    "dairy_eggs": "Dairy & eggs",
    "bakery_grains": "Bakery & grains",
    "pantry": "Pantry",
    "frozen": "Frozen food",
    "clothing": "Clothing & footwear",
    "household": "Household",
    "personal_care": "Personal care",
    "electronics": "Electronics",
    "services": "Fees & services",
    "other": "Uncategorized",
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    unaccented = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", unaccented))


def _phrases(*terms: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b")


# Specific product phrases are checked before categories that share ingredient words.
_ITEM_RULES = (
    ("services", _phrases(
        "service charge", "delivery fee", "shipping fee", "bag fee", "corkage", "deposit",
        "phi dich vu", "phi giao hang", "phi van chuyen", "tien coc", "phu thu",
    )),
    ("electronics", _phrases(
        "usb(?: c)?", "chargers?", "laptops?", "iphone", "ipad", "headphones?", "earbuds?",
        "keyboard", "usb cable", "power bank", "batteries", "hdmi", "mouse pad",
        "tai nghe", "cu sac", "cap sac", "sac du phong", "ban phim", "dien thoai",
    )),
    ("clothing", _phrases(
        "t shirts?", "shirts?", "jeans", "trousers", "pants", "socks", "jackets?",
        "hoodies", "hoodie", "dresses", "dress", "skirts?", "sneakers?", "sandals", "shoes", "clothing",
        "ao (?:thun|so mi|khoac|dai)", "quan (?:jeans|tay|bo|dui|short)",
        "giay (?:the thao|sneaker)", "quan ao", "vo chan", "tat chan", "vay dam",
    )),
    ("personal_care", _phrases(
        "shampoo", "conditioner", "tooth(?:paste|brush(?:es)?)", "deodorant", "body wash",
        "sunscreen", "sanitary pads", "diapers", "face wash", "moisturizer",
        "dau goi", "dau xa", "sua tam", "sua rua mat", "kem danh rang", "kem chong nang",
        "ban chai danh rang", "bang ve sinh", "ta em be",
    )),
    ("household", _phrases(
        "laundry", "detergent", "dish soap", "dishwashing", "bleach", "cleaning spray",
        "paper towels?", "toilet paper", "trash bags?", "wet wipes", "wet towels?", "napkins?",
        "water (?:filters?|bottles?)", "reusable bottle",
        "khan uot", "khan giay", "giay ve sinh", "nuoc rua chen", "nuoc giat", "bot giat",
        "nuoc lau san", "tui rac", "nuoc rua bat",
    )),
    ("frozen", _phrases("frozen", "dong lanh")),
    ("pantry", _phrases(
        "(?:instant|ground) coffee", "coffee (?:beans|grounds)", "tea bags?", "matcha powder",
        "baking soda", "cocoa powder", "cooking oil", "olive oil", "sesame oil", "peanut butter",
        "fish sauce", "soy sauce", "salad dressing", "ca phe (?:rang|xay|hoa tan|hat)",
        "tra tui loc", "bot matcha", "dau an", "nuoc mam", "nuoc tuong",
    )),
    ("snacks_desserts", _phrases(
        "ice cream", "(?:potato|tortilla) chips", "rice crackers", "bubble gum", "xoi xoai",
        "kem oc que", "kem vani", "banh (?:quy|ngot|trang tron)", "khoai tay chien",
        "keo deo", "chocopie", "kit kat",
    )),
    ("meals", _phrases(
        "avocado toast", "(?:sourdough|french) toast", "banh mi (?:ga|heo|bo|thit|trung|cha|pate)",
        "tom ?yum", "du du tom kho", "com (?:tam|ga|chien|suon|hop)", "goi (?:cuon|du du)",
        "bun (?:bo|cha|thit|rieu)", "mi xao", "hu tieu", "chao (?:ga|thit|suon)",
        "lau (?:thai|bo|ga|hai san)", "fried rice", "rice bowl",
    )),
    ("drinks", _phrases(
        "coffee", "espresso", "lattes?", "cappuccino", "americano", "macchiato", "mocha",
        "cold brew", "flat white", "tea", "coca cola", "coke", "pepsi", "sprite", "fanta",
        "sodas?", "juices?", "smoothies", "smoothie", "kombucha", "beers?", "wines?",
        "water", "aquafina", "dasani",
        "ca phe", "cafe sua", "bac xiu", "phin (?:sua|den)", "tra", "sinh to", "nuoc ep",
        "nuoc (?:ngot|suoi|khoang|dua|loc|cam)", "sua hat", "bia", "ruou",
    )),
    ("dairy_eggs", _phrases(
        "milk", "yoghurts?", "yogurts?", "cheese", "eggs?", "butter", "whipping cream",
        "sua (?:tuoi|chua|dac)", "trung (?:ga|vit|cut)", "pho mai", "bo dong vat",
    )),
    ("meals", _phrases(
        "pizza", "sandwich(?:es)?", "burgers?", "noodle soup", "soups?", "salads?", "pasta",
        "tacos?", "burritos?", "sushi", "dumplings", "hotpot", "hot pot", "banh xeo", "pho (?:bo|ga)",
    )),
    ("meat_seafood", _phrases(
        "beef", "pork", "chicken", "steaks?", "bacon", "ham", "ribs?", "sausages?",
        "lamb", "seafood", "salmon", "shrimp", "tuna", "prawns?", "squid", "crab", "fish",
        "thit", "xien (?:heo|ga|bo)", "suon", "uc ga", "dui ga", "ga nuong",
        "xuc xich", "hai san", "ca (?:hoi|ngu|basa|thu)", "tom (?:su|the|tuoi)", "thit cua",
    )),
    ("snacks_desserts", _phrases(
        "snacks?", "chips", "crisps", "popcorn", "crackers", "pretzels", "cookies?", "chocolate",
        "candy", "cakes?", "pies?", "desserts?", "brownies?", "donuts?", "doughnuts?", "granola bars?",
        "bim bim", "banh (?:kem|flan|bao)", "kem (?:dua|socola)", "socola",
    )),
    ("bakery_grains", _phrases(
        "bread", "baguettes?", "croissants?", "bagels?", "bread rolls?", "sourdough", "oats",
        "rice", "flour", "cereal", "gao", "banh mi", "bot mi", "yen mach", "ngu coc",
    )),
    ("produce", _phrases(
        "apples?", "bananas?", "tomato(?:es)?", "onions?", "carrots?", "potato(?:es)?", "lettuce",
        "broccoli", "mango(?:es|s)?", "avocados?", "cucumbers?", "strawberr(?:y|ies)", "fresh fruit",
        "rau", "ca chua", "ca rot", "khoai tay", "dua leo", "bi do", "bap cai", "chuoi", "xoai",
        "du du", "tao (?:my|do|xanh)", "nam (?:kim cham|rom|huong)", "hanh tay",
    )),
    ("pantry", _phrases(
        "(?:canned|tinned) (?:food|beans|corn)", "instant (?:noodles|ramen)", "spices?", "pepper",
        "salt", "sugar", "vinegar", "mayonnaise", "ketchup", "honey", "jam", "sauce",
        "gia vi", "mi (?:goi|hao hao)", "muoi", "duong (?:trang|nau|tinh luyen)", "giam (?:tao|gao)",
        "mat ong", "do hop", "hat nem",
    )),
)

def categorize_item(name: str) -> str:
    """Return the display category for a printed line item name."""
    normalized_name = _normalize(name)
    for category, pattern in _ITEM_RULES:
        if pattern.search(normalized_name):
            return category
    return "other"
