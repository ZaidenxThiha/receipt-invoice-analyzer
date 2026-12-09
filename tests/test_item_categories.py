import pytest

from src.item_categories import ITEM_CATEGORIES, categorize_item


@pytest.mark.parametrize(("name", "expected"), [
    ("XIÊN HEO NƯỚNG x1", "meat_seafood"),
    ("THÁP SƯỜN CAY (LỚN)", "meat_seafood"),
    ("ĐU ĐỦ TÔM KHÔ", "meals"),
    ("TOMYUM TÔM", "meals"),
    ("TRÀ ĐÁ ×2", "drinks"),
    ("  PHIN SỮA ĐÁ (L)", "drinks"),
    ("Freeze Trà Xanh (M)", "drinks"),
    ("XÔI XOÀI", "snacks_desserts"),
    ("Bánh Mì Gà Xé", "meals"),
    ("Khăn ướt", "household"),
    ("Chicken noodle soup", "meals"),
    ("Avocado Sourdough Toast", "meals"),
    ("Sweetened condensed milk", "dairy_eggs"),
    ("Sữa tươi TH True Milk 1L", "dairy_eggs"),
    ("Sữa Tươi Vinamilk", "dairy_eggs"),
    ("Trứng gà sạch Ba Huân", "dairy_eggs"),
    ("Ground coffee 500 g", "pantry"),
    ("Nước Mắm", "pantry"),
    ("Mì Hảo Hảo", "pantry"),
    ("Fish sauce", "pantry"),
    ("Nước suối Aquafina", "drinks"),
    ("Dâu-Tây strawberries", "produce"),
    ("Gạo ST25 Ông Cua 5kg", "bakery_grains"),
    ("Apple iPhone", "electronics"),
    ("Braided USB-C Cable 2m", "electronics"),
    ("Cotton T-shirt", "clothing"),
    ("Quần bò nữ", "clothing"),
    ("Delivery fee", "services"),
    ("Frozen shrimp", "frozen"),
    ("Ice cream", "snacks_desserts"),
    ("Dầu gội 180ml", "personal_care"),
    ("COFFEEHOUSE Promo 7298", "other"),
    ("SKU471220", "other"),
    ("", "other"),
])
def test_classifies_receipt_item_without_changing_name(name, expected):
    assert categorize_item(name) == expected
    assert expected in ITEM_CATEGORIES
