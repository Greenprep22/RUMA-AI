
from flask import Flask, request, jsonify, render_template_string
from app import create_database, load_neural_model, ruma_answer

server = Flask(__name__)

# Prepare RUMA AI
create_database()
load_neural_model()

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RUMA AI</title>
<style>
* { box-sizing: border-box; }
body {
    margin: 0;
    background: #080d0a;
    color: white;
    font-family: Arial, sans-serif;
}
header {
    padding: 20px;
    text-align: center;
    background: #101b14;
    border-bottom: 1px solid #245b35;
}
header h1 { color: #35df75; margin: 0; }
header p { color: #aab9ae; }
#chat {
    max-width: 750px;
    margin: 20px auto;
    padding: 15px;
    min-height: 60vh;
}
.message {
    padding: 13px;
    margin: 12px 0;
    border-radius: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
}
.user {
    background: #174b2b;
    margin-left: 35px;
}
.ai {
    background: #18231b;
    border: 1px solid #285638;
    margin-right: 35px;
}
#form {
    position: sticky;
    bottom: 0;
    display: flex;
    gap: 8px;
    max-width: 750px;
    margin: auto;
    padding: 12px;
    background: #080d0a;
}
input {
    flex: 1;
    min-width: 0;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #28633c;
    background: #142019;
    color: white;
}
button {
    border: 0;
    border-radius: 10px;
    padding: 0 20px;
    background: #20c765;
    color: #07140b;
    font-weight: bold;
}
</style>
</head>
<body>

<header>
    <h1>RUMA AI</h1>
    <p>Your Hausa and English AI Assistant</p>
</header>

<div id="chat">
    <div class="message ai">
        Sannu! Ni ce RUMA AI. Yaya zan taimaka maka?
    </div>
</div>

<form id="form">
    <input id="question" placeholder="Rubuta tambayarka..." autocomplete="off">
    <button type="submit">Send</button>
</form>

<script>
const form = document.getElementById("form");
const input = document.getElementById("question");
const chat = document.getElementById("chat");

function addMessage(text, type) {
    const div = document.createElement("div");
    div.className = "message " + type;
    div.textContent = text;
    chat.appendChild(div);
    window.scrollTo(0, document.body.scrollHeight);
}

form.addEventListener("submit", async function(event) {
    event.preventDefault();

    const question = input.value.trim();
    if (!question) return;

    addMessage(question, "user");
    input.value = "";

    const waiting = document.createElement("div");
    waiting.className = "message ai";
    waiting.textContent = "RUMA AI tana tunani...";
    chat.appendChild(waiting);

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({message: question})
        });

        const data = await response.json();
        waiting.textContent = data.answer || data.error || "Ba a samu amsa ba.";

    } catch (error) {
        waiting.textContent = "An samu matsalar haɗi. Sake gwadawa.";
    }
});
</script>

</body>
</html>
"""


@server.route("/")
def home():
    return render_template_string(HTML)


@server.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("message", "")).strip()

    if not question:
        return jsonify({"error": "Ka rubuta tambaya."}), 400

    try:
        answer = ruma_answer(question)
        return jsonify({"answer": answer})
    except Exception:
        server.logger.exception("RUMA AI error")
        return jsonify({"error": "RUMA AI ta samu matsala."}), 500


if __name__ == "__main__":
    server.run(host="0.0.0.0", port=5000)
