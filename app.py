
import os
import re
import sqlite3
from datetime import datetime

from chat import RumaChat

# ==========================================
# RUMA AI - MAIN APPLICATION
# Hausa + English Conversational AI
# ==========================================

APP_NAME = "RUMA AI"
DB_FILE = "ruma_ai.db"

ai_model = None


# ==========================================
# 1. DATABASE
# ==========================================

def connect_db():
    return sqlite3.connect(DB_FILE)


def create_database():
    with connect_db() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT UNIQUE,
                memory_value TEXT,
                created_at TEXT
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_message TEXT,
                ai_response TEXT,
                created_at TEXT
            )
        """)


# ==========================================
# 2. MEMORY SYSTEM
# ==========================================

def save_memory(key, value):

    key = key.strip().lower()
    value = value.strip()

    if not key or not value:
        return False

    with connect_db() as db:

        db.execute("""
            INSERT OR REPLACE INTO memories
            (memory_key, memory_value, created_at)
            VALUES (?, ?, ?)
        """, (
            key,
            value,
            datetime.now().isoformat()
        ))

    return True


def get_memory(key):

    with connect_db() as db:

        result = db.execute("""
            SELECT memory_value
            FROM memories
            WHERE memory_key = ?
        """, (key.lower(),)).fetchone()

    if result:
        return result[0]

    return None


def show_memories():

    with connect_db() as db:

        results = db.execute("""
            SELECT memory_key, memory_value
            FROM memories
            ORDER BY id DESC
        """).fetchall()

    return results


def delete_memory(key):

    with connect_db() as db:

        db.execute("""
            DELETE FROM memories
            WHERE memory_key = ?
        """, (key.lower(),))


# ==========================================
# 3. CONVERSATION HISTORY
# ==========================================

def save_conversation(question, answer):

    with connect_db() as db:

        db.execute("""
            INSERT INTO conversations
            (user_message, ai_response, created_at)
            VALUES (?, ?, ?)
        """, (
            question,
            answer,
            datetime.now().isoformat()
        ))


def get_history(limit=10):

    with connect_db() as db:

        return db.execute("""
            SELECT user_message, ai_response
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()


# ==========================================
# 4. LANGUAGE DETECTION
# ==========================================

def detect_language(text):

    words = text.lower().split()

    hausa_words = {
        "sannu", "yaya", "nake", "kake",
        "ina", "wane", "menene", "me",
        "yaya", "lafiya", "nagode",
        "hausawa", "hausa", "ne", "ce",
        "kuma", "amma", "don", "saboda"
    }

    english_words = {
        "hello", "how", "are", "you",
        "what", "where", "why", "when",
        "please", "thanks", "good",
        "morning", "evening", "name"
    }

    hausa_score = sum(
        1 for word in words if word in hausa_words
    )

    english_score = sum(
        1 for word in words if word in english_words
    )

    if hausa_score > english_score:
        return "hausa"

    if english_score > hausa_score:
        return "english"

    return "mixed"


# ==========================================
# 5. LEARN USER INFORMATION
# ==========================================

def learn_from_message(text):

    patterns = [
        r"sunana\s+(.+)",
        r"my name is\s+(.+)",
        r"ni\s+(.+)\s+nake"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            name = match.group(1).strip()

            if name:
                save_memory("name", name)
                return True

    return False


# ==========================================
# 6. CONVERSATION INTELLIGENCE
# ==========================================

def conversation_rules(question):

    text = question.lower().strip()

    language = detect_language(text)

    # Greeting
    greetings = [
        "sannu",
        "hello",
        "hi",
        "ina kwana",
        "barka da safe",
        "barka da yamma"
    ]

    if any(text == word for word in greetings):

        if language == "english":
            return "Hello! I am RUMA AI. How can I help you today?"

        return "Sannu! Ni ce RUMA AI. Yaya zan taimaka maka yau?"

    # Ask name
    if text in [
        "menene sunana",
        "sunana wanene",
        "what is my name",
        "do you know my name"
    ]:

        name = get_memory("name")

        if name:
            return f"Sunanka {name}." if language != "english" else f"Your name is {name}."

        return "Ban san sunanka ba tukuna. Ka gaya mini sunanka."

    # AI identity
    if text in [
        "waye ke",
        "waye ke nan",
        "what are you",
        "who are you"
    ]:

        return (
            "Ni RUMA AI ce, AI mai tattaunawa da Hausa da English."
        )

    # Thanks
    if text in ["nagode", "na gode", "thank you", "thanks"]:

        return (
            "Babu komai! Ina nan domin taimaka maka."
            if language != "english"
            else "You're welcome! I am here to help."
        )

    return None


# ==========================================
# 7. NEURAL NETWORK CONNECTION
# ==========================================

def load_neural_model():

    global ai_model

    try:

        ai_model = RumaChat()

        print("RUMA Neural Network: LOADED")

    except Exception as error:

        ai_model = None

        print("Neural Network ba ta samu ba:")
        print(error)


def neural_response(question):

    if ai_model is None:
        return None

    try:

        return ai_model.generate(
            question,
            max_tokens=40
        )

    except Exception as error:

        print("Model error:", error)

        return None


# ==========================================
# 8. MAIN AI BRAIN
# ==========================================

def ruma_answer(question):

    question = question.strip()

    if not question:
        return "Ka rubuta tambaya kafin in amsa."

    # Learn information
    learn_from_message(question)

    # Rule-based intelligence
    response = conversation_rules(question)

    if response:
        save_conversation(question, response)
        return response

    # Neural network
    response = neural_response(question)

    if response:
        save_conversation(question, response)
        return response

    response = (
        "Har yanzu ina koyon amsa irin wannan tambaya. "
        "Ka yi ƙoƙarin sake bayyana ta."
    )

    save_conversation(question, response)

    return response


# ==========================================
# 9. COMMAND SYSTEM
# ==========================================

def process_command(text):

    if text == "/help":

        return """
RUMA AI COMMANDS

/help       - Nuna umarni
/memory     - Nuna abin da na tuna
/history    - Nuna hirarraki
/exit       - Fita

/remember key=value
/delete key
"""

    if text == "/memory":

        memories = show_memories()

        if not memories:
            return "Babu memory tukuna."

        return "\n".join(
            f"{key}: {value}"
            for key, value in memories
        )

    if text == "/history":

        history = get_history()

        if not history:
            return "Babu tarihin hira."

        return "\n".join(
            f" Kai: {q}\n RUMA: {a}"
            for q, a in history
        )

    if text.startswith("/remember "):

        content = text[len("/remember "):]

        if "=" not in content:
            return "Yi amfani da: /remember key=value"

        key, value = content.split("=", 1)

        if save_memory(key, value):
            return "Na adana wannan bayanin."

        return "Ba a iya adana bayanin ba."

    if text.startswith("/delete "):

        key = text[len("/delete "):].strip()

        delete_memory(key)

        return "An goge memory ɗin da ka nema."

    return None


# ==========================================
# 10. START RUMA AI
# ==========================================

def start_ruma():

    create_database()

    print("=" * 45)
    print("          RUMA AI")
    print(" Hausa and English Artificial Intelligence")
    print("=" * 45)

    load_neural_model()

    print("\nRUMA AI tana shirye.")
    print("Rubuta /help domin ganin umarni.")
    print("Rubuta /exit domin fita.\n")

    while True:

        question = input("Kai: ").strip()

        if question.lower() == "/exit":
            print("RUMA AI: Sai an jima!")
            break

        command_result = process_command(question)

        if command_result is not None:

            print("\nRUMA AI:", command_result, "\n")
            continue

        answer = ruma_answer(question)

        print("\nRUMA AI:", answer, "\n")


if __name__ == "__main__":
    start_ruma()
