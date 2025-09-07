import sqlite3

faq_data = [
    ("What products do you sell?", "We sell a variety of products including snacks, sauces, and drinks."),
    ("Where are your physical stores located?", "We are an online-only business and do not have any physical stores."),
    ("What is your return policy?", "You can return any product within 30 days for a full refund."),
    ("How can I contact customer support?", "You can contact us via email at support@example.com or by phone at (555) 123-4567."),
    ("What types of snacks do you sell?", "Our snacks include savory chips, pretzels, cookies, and chocolates, including gluten-free and vegan options."),
    ("What are your business hours and days?", "9am to 9pm Monday to Friday.")
]

def initialize_database():
    conn = sqlite3.connect("faq.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS faqs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL
    )
    """)

    cursor.execute("DELETE FROM faqs")  # Clear old data
    cursor.executemany("INSERT INTO faqs (question, answer) VALUES (?, ?)", faq_data)

    conn.commit()
    conn.close()
    print("Database initialized and seeded successfully.")

if __name__ == "__main__":
    initialize_database()
